"""Score the detectors and the fused pipeline on the D-Fire test split.

Two kinds of numbers come out:
- standard detector metrics (precision, recall, mAP) from Ultralytics `val`;
- precision, recall and F1 of each configuration at the pipeline's own operating point
  (confidence 0.25), with one-to-one matching at IoU 0.5. This is where the fused
  pipeline is compared with each detector alone.

Example:
    python evaluate.py --data-root "/path/to/smoke-fire-detection-yolo" --out results.json
"""
import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from main import fuse_detections

CLASSES = {0: "smoke", 1: "fire"}


def read_labels(path, w, h):
    if not path.exists():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int32)
    rows = [r.split() for r in path.read_text().splitlines() if r.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int32)
    a = np.array(rows, dtype=np.float32)
    cls, cx, cy, bw, bh = a[:, 0], a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    return boxes, cls.astype(np.int32)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def count_matches(boxes, scores, gt, iou_thr=0.5):
    """Greedy one-to-one matching, most confident prediction first. Returns (tp, fp, fn)."""
    if len(boxes) == 0:
        return 0, 0, len(gt)
    order = np.argsort(-scores)
    iou = iou_matrix(boxes[order], gt)
    taken = np.zeros(len(gt), bool)
    tp = 0
    for row in iou:
        row = np.where(taken, -1.0, row)
        j = int(row.argmax()) if len(row) else -1
        if j >= 0 and row[j] >= iou_thr:
            taken[j] = True
            tp += 1
    return tp, len(boxes) - tp, len(gt) - tp


def detector_metrics(weights, imgsz, data_yaml, split):
    m = YOLO(weights).val(data=data_yaml, split=split, imgsz=imgsz, batch=16, plots=False,
                          verbose=False, device="cpu")
    return {"precision": float(m.box.mp), "recall": float(m.box.mr),
            "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}


def pipeline_metrics(model_a, model_b, images, labels_dir, conf):
    configs = ["detector A", "detector B", "fused", "fused, no smoke filter"]
    totals = {c: {k: [0, 0, 0] for k in CLASSES} for c in configs}
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise FileNotFoundError(img_path)
        h, w = frame.shape[:2]
        gt_boxes, gt_cls = read_labels(labels_dir / f"{img_path.stem}.txt", w, h)

        per_model = []
        for model, size in ((model_a, 640), (model_b, 416)):
            r = model.predict(frame, imgsz=size, conf=conf, verbose=False)[0]
            per_model.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                              r.boxes.cls.cpu().numpy().astype(int)))

        outputs = {"detector A": per_model[0], "detector B": per_model[1]}
        boxes = np.concatenate([p[0] for p in per_model])
        scores = np.concatenate([p[1] for p in per_model])
        classes = np.concatenate([p[2] for p in per_model])
        ids = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(per_model)])
        for name, smoke_id in (("fused", 0), ("fused, no smoke filter", -1)):
            if len(boxes):
                outputs[name] = fuse_detections(list(boxes), list(scores), list(classes), list(ids),
                                                frame.shape, smoke_class_id=smoke_id)
            else:
                outputs[name] = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))

        for name, (b, s, c) in outputs.items():
            b, s, c = np.asarray(b).reshape(-1, 4), np.asarray(s), np.asarray(c)
            for k in CLASSES:
                tp, fp, fn = count_matches(b[c == k], s[c == k], gt_boxes[gt_cls == k])
                t = totals[name][k]
                t[0] += tp; t[1] += fp; t[2] += fn

    result = {}
    for name, per_class in totals.items():
        result[name] = {}
        for k, (tp, fp, fn) in per_class.items():
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            result[name][CLASSES[k]] = {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder that contains data/{val,test}/{images,labels}")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model-a", default="yolo26v2.pt")
    ap.add_argument("--model-b", default="p2yolo12.pt")
    ap.add_argument("--baseline", default="kaggleFirev2.pt", help="plain YOLOv12n, optional")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    root = Path(args.data_root)
    yaml_text = (f"path: {root}\ntrain: data/val/images\nval: data/val/images\n"
                 f"test: data/test/images\nnames: ['smoke', 'fire']\n")
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(yaml_text)
        data_yaml = f.name

    out = {"split": args.split, "conf": args.conf, "detectors": {}}
    runs = [("detector A, 640 px", args.model_a, 640), ("detector B, 416 px", args.model_b, 416),
            ("detector B, 640 px", args.model_b, 640)]
    if args.baseline and Path(args.baseline).exists():
        runs.append(("YOLOv12n baseline, 640 px", args.baseline, 640))
    for name, weights, size in runs:
        out["detectors"][name] = detector_metrics(weights, size, data_yaml, args.split)
        print(name, out["detectors"][name])

    images = sorted((root / "data" / args.split / "images").glob("*.jpg"))
    out["pipeline"] = pipeline_metrics(YOLO(args.model_a), YOLO(args.model_b), images,
                                       root / "data" / args.split / "labels", args.conf)
    out["n_images"] = len(images)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["pipeline"], indent=2))


if __name__ == "__main__":
    main()
