"""SAHI against a P2 head: accuracy by object size and time per image on the test split.

Compares, on the same images, GPU and FP32 settings:
- the plain YOLOv12n baseline at 640 px,
- the same baseline with SAHI (sliced inference, 640 px slices, 20% overlap, plus the
  full-image pass, GREEDYNMM merge: the SAHI defaults apart from the slice size),
- detector B (YOLOv12n with a P2 head) at 640 px and at 416 px, without slicing.
Precision, recall and F1 at conf 0.25 use the one-to-one IoU 0.5 matching of evaluate.py.
Recall is also split by ground-truth box area (COCO: small < 32^2, medium < 96^2, large).
Time per image covers inference and merging, with torch.cuda.synchronize, after 20 warmup images.

    python scripts/eval_sahi.py --data-root D:/dev/data/smoke-fire-detection-yolo --json results/sahi_vs_p2.json

Other SAHI settings are added to the same file under their own key, for example:

    python scripts/eval_sahi.py ... --configs baseline_sahi --postprocess NMS --match-metric IOU \
        --sahi-key baseline_sahi_nms_iou --json results/sahi_vs_p2.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import sahi
import torch
import ultralytics
import yaml
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import add_counts, iou_matrix, read_labels, rows, summarize  # noqa: E402

SIZES = {"small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, float("inf"))}
WARMUP = 20


def matched_gt(boxes, scores, gt, iou_thr=0.5):
    """Same greedy matching as evaluate.count_matches, returning which ground-truth boxes were found."""
    found = np.zeros(len(gt), bool)
    if len(boxes) == 0 or len(gt) == 0:
        return found
    order = np.argsort(-scores, kind="stable")
    for row in iou_matrix(boxes[order], gt):
        row = np.where(found, -1.0, row)
        j = int(row.argmax())
        if row[j] >= iou_thr:
            found[j] = True
    return found


def plain_predictor(weights, imgsz, conf):
    model = YOLO(weights)

    def run(bgr):
        r = model.predict(bgr, imgsz=imgsz, conf=conf, verbose=False, rect=False, device=0)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)

    return run


def sahi_predictor(weights, slice_size, overlap, conf, batch_size, post):
    model = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=weights,
                                               confidence_threshold=conf, device="cuda:0", image_size=slice_size)

    def run(bgr):
        res = get_sliced_prediction(np.ascontiguousarray(bgr[..., ::-1]), model, slice_height=slice_size,
                                    slice_width=slice_size, overlap_height_ratio=overlap,
                                    overlap_width_ratio=overlap, batch_size=batch_size, verbose=0,
                                    perform_standard_pred=post["perform_standard_pred"],
                                    postprocess_type=post["postprocess"], postprocess_match_metric=post["match_metric"],
                                    postprocess_match_threshold=post["match_threshold"])
        preds = res.object_prediction_list
        if not preds:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        return (np.array([p.bbox.to_xyxy() for p in preds], np.float32),
                np.array([p.score.value for p in preds], np.float32),
                np.array([p.category.id for p in preds], int))

    return run


def evaluate(run, images, labels_dir, names, dump=None):
    totals = {k: [0, 0, 0] for k in names}
    size_found = {s: 0 for s in SIZES}
    size_total = {s: 0 for s in SIZES}
    times, times_720p = [], []
    for i, p in enumerate(images):
        bgr = cv2.imread(str(p))
        h, w = bgr.shape[:2]
        gt_boxes, gt_cls = read_labels(labels_dir / f"{p.stem}.txt", w, h)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        boxes, scores, classes = run(bgr)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        if i >= WARMUP:
            times.append(dt)
            if (w, h) == (1280, 720):
                times_720p.append(dt)
        add_counts(totals, boxes, scores, classes, gt_boxes, gt_cls)
        if dump is not None:
            dump.write(json.dumps({"file": p.name, "w": w, "h": h, "det": rows(boxes, scores, classes)}) + "\n")
        area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        found = np.zeros(len(gt_boxes), bool)
        for k in names:
            sel = gt_cls == k
            found[sel] = matched_gt(np.asarray(boxes)[classes == k].reshape(-1, 4), np.asarray(scores)[classes == k],
                                    gt_boxes[sel])
        for s, (lo, hi) in SIZES.items():
            in_bucket = (area >= lo) & (area < hi)
            size_total[s] += int(in_bucket.sum())
            size_found[s] += int((found & in_bucket).sum())

    def t(v):
        return {"median_ms": float(np.median(v)), "p99_ms": float(np.percentile(v, 99)),
                "mean_ms": float(np.mean(v)), "n": len(v)} if v else None

    return {"metrics": summarize(totals, names),
            "recall_by_size": {s: {"found": size_found[s], "total": size_total[s],
                                   "recall": size_found[s] / size_total[s] if size_total[s] else 0.0}
                               for s in SIZES},
            "time_per_image": t(times), "time_per_image_1280x720": t(times_720p)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--baseline", default=str(ROOT / "models/baseline_yolo12n.pt"))
    ap.add_argument("--model-b", default=str(ROOT / "models/detector_b_yolo12n_p2.pt"))
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--sahi-batch", type=int, default=1)
    ap.add_argument("--postprocess", default="GREEDYNMM", choices=["GREEDYNMM", "NMM", "NMS", "LSNMS"])
    ap.add_argument("--match-metric", default="IOS", choices=["IOS", "IOU"])
    ap.add_argument("--match-threshold", type=float, default=0.5)
    ap.add_argument("--no-standard-pred", action="store_true", help="slices only, without the full-image pass")
    ap.add_argument("--sahi-key", default="baseline_sahi", help="key of the SAHI result in the JSON file")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0, help="N evenly spaced images only, for a quick check")
    ap.add_argument("--configs", nargs="+", default=["baseline", "baseline_sahi", "b_640", "b_416"])
    ap.add_argument("--json", default="")
    ap.add_argument("--dump-dir", default="", help="optional folder for <config>.jsonl per-image detections")
    args = ap.parse_args()
    post = {"slice": args.slice, "overlap": args.overlap, "batch_size": args.sahi_batch,
            "perform_standard_pred": not args.no_standard_pred, "postprocess": args.postprocess,
            "match_metric": args.match_metric, "match_threshold": args.match_threshold}

    root = Path(args.data_root)
    names = dict(enumerate(yaml.safe_load((root / "data.yaml").read_text())["names"]))
    for w in (args.baseline, args.model_b):
        if YOLO(w).names != names:
            raise SystemExit(f"class order of {w} differs from the dataset {names}")
    images = sorted((root / "data" / args.split / "images").glob("*.jpg"))
    if args.limit:
        images = images[:: max(1, len(images) // args.limit)][: args.limit]  # spread over the split
    labels = root / "data" / args.split / "labels"

    sahi_name = (f"YOLOv12n baseline + SAHI, {args.slice} px slices, overlap {args.overlap}, "
                 f"{args.postprocess} {args.match_metric} {args.match_threshold}"
                 + (", slices only" if args.no_standard_pred else ""))
    configs = {
        "baseline": ("YOLOv12n baseline, 640 px", lambda: plain_predictor(args.baseline, 640, args.conf)),
        "baseline_sahi": (sahi_name, lambda: sahi_predictor(args.baseline, args.slice, args.overlap, args.conf,
                                                            args.sahi_batch, post)),
        "b_640": ("detector B (YOLOv12n + P2), 640 px", lambda: plain_predictor(args.model_b, 640, args.conf)),
        "b_416": ("detector B (YOLOv12n + P2), 416 px", lambda: plain_predictor(args.model_b, 416, args.conf)),
    }
    out = {"split": args.split, "n_images": len(images), "conf": args.conf, "iou_match": 0.5,
           "env": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "ultralytics": ultralytics.__version__, "sahi": sahi.__version__, "precision": "fp32"},
           "configs": {}}
    if args.json and Path(args.json).exists():  # add to the results of earlier runs
        old = json.loads(Path(args.json).read_text())
        if (old["split"], old["n_images"], old["conf"]) != (out["split"], out["n_images"], out["conf"]):
            raise SystemExit(f"{args.json} holds a different split, image count or conf")
        out["configs"] = old["configs"]
    for key in args.configs:
        label, make = configs[key]
        print(label, flush=True)
        is_sahi = key == "baseline_sahi"
        if is_sahi:
            key = args.sahi_key
        dump = None
        if args.dump_dir:
            Path(args.dump_dir).mkdir(parents=True, exist_ok=True)
            dump = open(Path(args.dump_dir) / f"{key}.jsonl", "w")
        try:
            res = evaluate(make(), images, labels, names, dump)
        finally:
            if dump is not None:
                dump.close()
        if is_sahi:
            res = {"sahi": post, **res}
        out["configs"][key] = {"label": label, **res}
        a, tm = res["metrics"]["all"], res["time_per_image"]
        print(f"  P {a['precision']:.4f} R {a['recall']:.4f} F1 {a['f1']:.4f} | recall small "
              f"{res['recall_by_size']['small']['recall']:.4f} | {tm['median_ms']:.1f} ms median", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
        print("wrote", args.json)


if __name__ == "__main__":
    main()
