"""Score the detectors and the fused pipeline on the D-Fire test split.

Two kinds of numbers come out:
- standard detector metrics (precision, recall, mAP) from Ultralytics `val`;
- precision, recall and F1 of each configuration at the pipeline's own operating point
  (confidence 0.25), with one-to-one matching at IoU 0.5. This is where the fused
  pipeline is compared with each detector alone.

Class ids are read from the models' own `names`, never hard-coded.

Example:
    python evaluate.py --data-root "/path/to/smoke-fire-detection-yolo" --out results/eval_test.json
"""
import argparse
import json
import platform
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO

from main import fuse_detections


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
    order = np.argsort(-scores, kind="stable")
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


def detector_metrics(weights, imgsz, data_yaml, split, device):
    m = YOLO(weights).val(data=data_yaml, split=split, imgsz=imgsz, batch=16, plots=False,
                          verbose=False, device=device)
    return {"precision": float(m.box.mp), "recall": float(m.box.mr),
            "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}


def pipeline_metrics(model_a, model_b, images, labels_dir, conf, device):
    classes = model_a.names
    smoke_id = next(k for k, v in classes.items() if v == "smoke")
    configs = ["detector A", "detector B", "fused", "fused, no smoke filter"]
    totals = {c: {k: [0, 0, 0] for k in classes} for c in configs}
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise FileNotFoundError(img_path)
        h, w = frame.shape[:2]
        gt_boxes, gt_cls = read_labels(labels_dir / f"{img_path.stem}.txt", w, h)

        per_model = []
        for model, size in ((model_a, 640), (model_b, 416)):
            r = model.predict(frame, imgsz=size, conf=conf, verbose=False, device=device,
                              rect=False)[0]
            per_model.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                              r.boxes.cls.cpu().numpy().astype(int)))

        outputs = {"detector A": per_model[0], "detector B": per_model[1]}
        boxes = np.concatenate([p[0] for p in per_model])
        scores = np.concatenate([p[1] for p in per_model])
        classes = np.concatenate([p[2] for p in per_model])
        ids = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(per_model)])
        # smoke id -1 matches no class, which switches the oversized smoke filter off
        for name, sid in (("fused", smoke_id), ("fused, no smoke filter", -1)):
            if len(boxes):
                outputs[name] = fuse_detections(list(boxes), list(scores), list(classes), list(ids),
                                                frame.shape, smoke_class_id=sid)
            else:
                outputs[name] = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))

        for name, (b, s, c) in outputs.items():
            b, s, c = np.asarray(b).reshape(-1, 4), np.asarray(s), np.asarray(c)
            for k in classes:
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
            result[name][classes[k]] = {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder that contains data/{val,test}/{images,labels}")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model-a", default="yolo26v2.pt")
    ap.add_argument("--model-b", default="p2yolo12.pt")
    ap.add_argument("--baseline", default="kaggleFirev2.pt", help="plain YOLOv12n, optional")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/eval_test.json")
    args = ap.parse_args()

    root = Path(args.data_root)
    model_a, model_b = YOLO(args.model_a), YOLO(args.model_b)
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    if model_a.names != model_b.names or list(model_a.names.values()) != list(names):
        raise ValueError(f"class order differs: A {model_a.names}, B {model_b.names}, dataset {names}")

    cfg = {"path": str(root), "train": "data/val/images", "val": "data/val/images",
           "test": "data/test/images", "names": dict(enumerate(names))}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(yaml.safe_dump(cfg, sort_keys=False))
        data_yaml = f.name

    out = {"split": args.split, "conf": args.conf, "detectors": {},
           "env": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                   "device": torch.cuda.get_device_name(0) if args.device != "cpu" else platform.processor(),
                   "precision": "FP32"}}
    runs = [("detector A, 640 px", args.model_a, 640), ("detector B, 416 px", args.model_b, 416),
            ("detector B, 640 px", args.model_b, 640)]
    if args.baseline and Path(args.baseline).exists():
        runs.append(("YOLOv12n baseline, 640 px", args.baseline, 640))
    for name, weights, size in runs:
        out["detectors"][name] = detector_metrics(weights, size, data_yaml, args.split, args.device)
        print(name, out["detectors"][name])

    images = sorted((root / "data" / args.split / "images").glob("*.jpg"))
    out["pipeline"] = pipeline_metrics(model_a, model_b, images, root / "data" / args.split / "labels",
                                       args.conf, args.device)
    out["n_images"] = len(images)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["pipeline"], indent=2))


if __name__ == "__main__":
    main()
