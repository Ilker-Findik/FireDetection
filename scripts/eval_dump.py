"""Precision, recall and F1 of a detection dump on a labelled split, scored exactly like evaluate.py.

The dump comes from `fire_trt --source <split>/images --dump ...` (or scripts/bench_python.py on
images); every line holds one image's detections for detector A, detector B and the fused output.

    python scripts/eval_dump.py --dump results/dumps/test_trt_fp16.jsonl --data-root D:/dev/data/smoke-fire-detection-yolo
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import add_counts, read_labels, summarize  # noqa: E402

CONFIGS = {"a": "detector A", "b": "detector B", "fused": "fused"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    root = Path(args.data_root)
    names = dict(enumerate(yaml.safe_load((root / "data.yaml").read_text())["names"]))
    labels = root / "data" / args.split / "labels"
    images = {p.name for p in (root / "data" / args.split / "images").glob("*.jpg")}
    totals = {c: {k: [0, 0, 0] for k in names} for c in CONFIGS}
    seen = set()
    with open(args.dump) as f:
        for line in f:
            d = json.loads(line)
            seen.add(d["file"])
            gt_boxes, gt_cls = read_labels(labels / f"{Path(d['file']).stem}.txt", d["w"], d["h"])
            for key in CONFIGS:
                det = np.asarray(d[key], np.float32).reshape(-1, 6)
                add_counts(totals[key], det[:, :4], det[:, 4], det[:, 5], gt_boxes, gt_cls)
    if seen != images:
        raise SystemExit(f"dump covers {len(seen)} images, the split has {len(images)}")

    out = {"dump": Path(args.dump).name, "split": args.split, "n_images": len(seen),
           "pipeline": {CONFIGS[k]: summarize(t, names) for k, t in totals.items()}}
    for name, res in out["pipeline"].items():
        a = res["all"]
        print(f"{name:12s} P {a['precision']:.4f}  R {a['recall']:.4f}  F1 {a['f1']:.4f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
        print("wrote", args.json)


if __name__ == "__main__":
    main()
