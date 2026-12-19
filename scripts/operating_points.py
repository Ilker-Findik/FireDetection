"""Precision, recall and F1 of each configuration over a range of confidence thresholds, plus
image-level alarm rates, from per-image detection dumps.

Every other result in this repository uses one shared threshold, conf 0.25. A configuration that
emits many low-score boxes (SAHI) can look worse at 0.25 than at its own best threshold, so this
sweep checks whether the ranking depends on that choice. The dumps hold every box with score >=
0.25, so raising the threshold only needs filtering, no new inference.

Image level, as a fire alarm would use it: an image raises an alarm when any box passes the
threshold. Detection rate = share of images with at least one labelled box that raise an alarm;
false-alarm rate = share of images without labels that raise one.

The sweep runs on the test split itself, so the best threshold of each row is optimistic for every
configuration alike; it is a robustness check, not a tuned operating point.

    python scripts/operating_points.py --data-root D:/dev/data/smoke-fire-detection-yolo \
        --python D:/dev/out/test_python.jsonl --sahi-dir D:/dev/out/sahi_dumps \
        --json results/operating_points.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import add_counts, read_labels  # noqa: E402

# key, label, dump, field
CONFIGS = [
    ("baseline", "YOLOv12n baseline, 640 px", "python", "baseline"),
    ("baseline_sahi", "baseline + SAHI, GREEDYNMM merge", "sahi:baseline_sahi", "det"),
    ("baseline_sahi_nms_iou", "baseline + SAHI, NMS merge", "sahi:baseline_sahi_nms_iou", "det"),
    ("b_640", "detector B (P2 head), 640 px", "python", "b_640"),
    ("b_416", "detector B (P2 head), 416 px", "python", "b"),
    ("a", "detector A, 640 px", "python", "a"),
    ("fused", "fused pipeline (A + B at 416 px)", "python", "fused"),
]
THRESHOLDS = [round(0.25 + 0.05 * i, 2) for i in range(12)]


def read_dump(path, field, files):
    rows = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            rows[d["file"]] = np.asarray(d[field], np.float32).reshape(-1, 6)
    missing = [n for n in files if n not in rows]
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} images, e.g. {missing[0]}")
    return [rows[n] for n in files]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--python", required=True, help="evaluate.py --dump output")
    ap.add_argument("--sahi-dir", required=True, help="eval_sahi.py --dump-dir folder")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    root = Path(args.data_root)
    names = dict(enumerate(yaml.safe_load((root / "data.yaml").read_text())["names"]))
    labels = root / "data" / args.split / "labels"
    image_dir = root / "data" / args.split / "images"
    files = sorted(p.name for p in image_dir.glob("*.jpg"))
    sizes = {}
    with open(args.python) as f:
        for line in f:
            d = json.loads(line)
            sizes[d["file"]] = (d["w"], d["h"])
    gts = [read_labels(labels / f"{Path(n).stem}.txt", *sizes[n]) for n in files]
    positive = np.array([len(g[0]) > 0 for g in gts])

    out = {"split": args.split, "n_images": len(files), "n_positive_images": int(positive.sum()),
           "n_negative_images": int((~positive).sum()), "thresholds": THRESHOLDS, "configs": {}}
    for key, label, dump, field in CONFIGS:
        path = args.python if dump == "python" else Path(args.sahi_dir) / f"{dump.split(':')[1]}.jsonl"
        dets = read_dump(path, field, files)
        box, image = [], []
        for t in THRESHOLDS:
            totals = {k: [0, 0, 0] for k in names}
            alarm = np.zeros(len(files), bool)
            for i, (det, (gb, gc)) in enumerate(zip(dets, gts)):
                keep = det[det[:, 4] >= t]
                alarm[i] = len(keep) > 0
                add_counts(totals, keep[:, :4], keep[:, 4], keep[:, 5].astype(int), gb, gc)
            tp, fp, fn = (sum(v[j] for v in totals.values()) for j in range(3))
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            box.append({"threshold": t, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                        "tp": tp, "fp": fp, "fn": fn})
            image.append({"threshold": t, "detection_rate": float(alarm[positive].mean()),
                          "false_alarm_rate": float(alarm[~positive].mean())})
        best = max(box, key=lambda b: b["f1"])
        out["configs"][key] = {"label": label, "box": box, "image": image,
                               "best_f1": {"threshold": best["threshold"], "f1": best["f1"]}}
        print(f"{label:36s} F1@0.25 {box[0]['f1']:.4f}  best F1 {best['f1']:.4f} at {best['threshold']:.2f}  "
              f"image: detect {image[0]['detection_rate']:.3f} false alarm {image[0]['false_alarm_rate']:.3f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
        print("wrote", args.json)


if __name__ == "__main__":
    main()
