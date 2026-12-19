"""Dump inputs and outputs of the Python fusion stage for the C++ golden test.

Real cases come from both detectors on test-split images. Synthetic cases are random boxes
built to hit every branch of the fusion: nested boxes, tied scores, score gaps right at the
0.03 margin, oversized smoke and fire/smoke overlaps. Floats are written from float32 values,
so the C++ side can compare bit for bit.

Example:
    python scripts/dump_fusion_golden.py --data-root D:/dev/data/smoke-fire-detection-yolo \
        --model-a weights/detector_a.pt --model-b weights/detector_b.pt
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import fuse_detections, load_models  # noqa: E402


def run_fusion(boxes, scores, classes, model_ids, w, h, smoke_id):
    if len(boxes) == 0:
        return []
    b, s, c = fuse_detections(list(boxes), list(scores), list(classes), list(model_ids), (h, w, 3),
                              smoke_class_id=smoke_id)
    return [[*map(float, b[i]), float(s[i]), int(c[i])] for i in range(len(b))]


def make_case(name, boxes, scores, classes, model_ids, w, h, smoke_id):
    inputs = [[*map(float, boxes[i]), float(scores[i]), int(classes[i]), int(model_ids[i])]
              for i in range(len(boxes))]
    return {"name": name, "frame_w": w, "frame_h": h, "smoke_class_id": smoke_id, "inputs": inputs,
            "outputs": run_fusion(boxes, scores, classes, model_ids, w, h, smoke_id)}


def real_cases(model_a, model_b, images, smoke_id, device):
    cases = []
    for path in images:
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        per_model = []
        for model, size in ((model_a, 640), (model_b, 416)):
            r = model.predict(frame, imgsz=size, conf=0.25, verbose=False, device=device, rect=False)[0]
            per_model.append((r.boxes.xyxy.cpu().numpy().astype(np.float32),
                              r.boxes.conf.cpu().numpy().astype(np.float32),
                              r.boxes.cls.cpu().numpy().astype(np.int32)))
        boxes = np.concatenate([p[0] for p in per_model]).reshape(-1, 4)
        scores = np.concatenate([p[1] for p in per_model])
        classes = np.concatenate([p[2] for p in per_model])
        ids = np.concatenate([np.full(len(p[0]), i, np.int32) for i, p in enumerate(per_model)])
        for sid in (smoke_id, -1):
            cases.append(make_case(f"{path.stem}/smoke{sid}", boxes, scores, classes, ids, w, h, sid))
    return cases


def synthetic_boxes(rng, w, h):
    boxes, scores, classes, ids = [], [], [], []

    def add(x1, y1, x2, y2):
        x1, x2 = sorted((float(np.clip(x1, 0, w)), float(np.clip(x2, 0, w))))
        y1, y2 = sorted((float(np.clip(y1, 0, h)), float(np.clip(y2, 0, h))))
        step = rng.choice([0.0, 0.01, 0.05])  # quantized scores give ties and exact 0.03 gaps
        s = rng.uniform(0.25, 1.0)
        s = round(s / step) * step if step else s
        boxes.append([x1, y1, x2, y2])
        scores.append(min(max(s, 0.25), 1.0))
        classes.append(int(rng.integers(0, 2)))
        ids.append(int(rng.integers(0, 2)))

    for _ in range(int(rng.integers(1, 5))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        bw, bh = rng.uniform(8, 0.6 * w), rng.uniform(8, 0.6 * h)
        for _ in range(int(rng.integers(1, 7))):
            kind = int(rng.integers(0, 3))
            if kind == 0:  # jittered copy of the cluster box
                j = rng.normal(0, 0.1, 4) * [bw, bh, bw, bh]
                add(cx - bw / 2 + j[0], cy - bh / 2 + j[1], cx + bw / 2 + j[2], cy + bh / 2 + j[3])
            elif kind == 1:  # box nested inside the cluster box
                f = rng.uniform(0.2, 0.9)
                ox, oy = rng.uniform(0, 1 - f) * bw, rng.uniform(0, 1 - f) * bh
                add(cx - bw / 2 + ox, cy - bh / 2 + oy, cx - bw / 2 + ox + f * bw, cy - bh / 2 + oy + f * bh)
            else:  # exact copy, often with the other class or detector
                add(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
    if rng.random() < 0.4:  # near full-frame box, the oversized smoke filter's target
        m = rng.uniform(0, 0.12)
        add(m * w, m * h, (1 - m) * w, (1 - m) * h)
    return (np.array(boxes, np.float32), np.array(scores, np.float32), np.array(classes, np.int32),
            np.array(ids, np.int32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--model-a", required=True)
    ap.add_argument("--model-b", required=True)
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--n-synthetic", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="cpp/tests/data/fusion_golden.json")
    args = ap.parse_args()

    model_a, model_b, names, smoke_id = load_models(args.model_a, args.model_b)
    images = sorted((args.data_root / "data" / "test" / "images").glob("*.jpg"))
    images = images[:: max(1, len(images) // args.n_images)][: args.n_images]
    cases = real_cases(model_a, model_b, images, smoke_id, args.device)

    rng = np.random.default_rng(0)
    for i in range(args.n_synthetic):
        w, h = [(640, 480), (1280, 720), (1920, 1080), (416, 416)][i % 4]
        b, s, c, m = synthetic_boxes(rng, w, h)
        cases.append(make_case(f"synthetic_{i:03d}", b, s, c, m, w, h, smoke_id if i % 3 else -1))

    out = {"names": {int(k): v for k, v in names.items()}, "cases": cases}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    n_in = sum(len(c["inputs"]) for c in cases)
    n_out = sum(len(c["outputs"]) for c in cases)
    print(f"{args.out}: {len(cases)} cases, {n_in} input boxes, {n_out} output boxes")


if __name__ == "__main__":
    main()
