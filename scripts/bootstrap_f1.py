"""Paired bootstrap of F1 and small-object recall differences between pipeline configurations on the same test images.

Every configuration is read from a per-image detection dump (evaluate.py --dump, eval_sahi.py
--dump-dir, or the C++ fire_trt --dump) and scored per image exactly like evaluate.py (IoU 0.5,
same class, conf 0.25). A resample draws images with replacement and scores both sides of a
comparison on the same draw, so the interval is for the difference itself.

Two resampling units are reported:
- image: every image on its own;
- block: runs of 20 consecutive file names with the same prefix (AoF, WEB, PublicDataset). The
  AoF images are video frames, and neighbouring frames are close to duplicates, so image-level
  intervals can be too narrow; the block intervals are the conservative ones.

    python scripts/bootstrap_f1.py --data-root D:/dev/data/smoke-fire-detection-yolo \
        --python D:/dev/out/test_python.jsonl --cpp-fp32 D:/dev/out/test_cpp_fp32.jsonl \
        --cpp-fp16 D:/dev/out/test_cpp_fp16.jsonl --sahi-dir D:/dev/out/sahi_dumps \
        --json results/bootstrap_f1.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import add_counts, iou_matrix, read_labels  # noqa: E402



def matched_gt(boxes, scores, gt, iou_thr=0.5):
    """same greedy matching as scripts/eval_sahi.py: which ground-truth boxes were found"""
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


# (metric, group, label, test run, reference run); a run is "<dump>:<key>", difference = test - reference
COMPARISONS = [
    ("f1", "What the fusion adds", "fused pipeline vs the YOLOv12n baseline alone", "python:fused", "python:baseline"),
    ("f1", "What the fusion adds", "fused pipeline vs detector A alone", "python:fused", "python:a"),
    ("f1", "What the fusion adds", "fused pipeline vs detector B alone (416 px)", "python:fused", "python:b"),
    ("f1", "What the fusion adds", "oversized-smoke filter, on vs off", "python:fused", "python:fused_no_filter"),
    ("f1", "Small objects: P2 head vs SAHI", "P2 head (detector B vs baseline, 640 px)", "python:b_640",
     "python:baseline"),
    ("f1", "Small objects: P2 head vs SAHI", "SAHI on the baseline, GREEDYNMM merge", "sahi_greedy:det",
     "python:baseline"),
    ("f1", "Small objects: P2 head vs SAHI", "SAHI on the baseline, NMS merge", "sahi_nms:det", "python:baseline"),
    ("f1", "Small objects: P2 head vs SAHI", "detector B at 416 px instead of 640 px", "python:b", "python:b_640"),
    ("f1", "Porting to TensorRT", "C++ TensorRT FP32 vs Python (fused)", "cpp_fp32:fused", "python:fused"),
    ("f1", "Porting to TensorRT", "TensorRT FP16 vs FP32 (fused)", "cpp_fp16:fused", "cpp_fp32:fused"),
    ("recall_small", "Small-object recall", "P2 head vs baseline, both 640 px", "python:b_640", "python:baseline"),
    ("recall_small", "Small-object recall", "SAHI NMS merge vs the baseline", "sahi_nms:det", "python:baseline"),
    ("recall_small", "Small-object recall", "SAHI NMS merge vs the P2 head at 640 px", "sahi_nms:det",
     "python:b_640"),
    ("recall_small", "Small-object recall", "detector B at 416 px instead of 640 px", "python:b", "python:b_640"),
]
SMALL = 32 ** 2
BLOCK = 20


def per_image_counts(dump, key, files, labels_dir, names):
    """per image: F1 counts (TP, FP, FN summed over classes) and small-object counts (found, total)"""
    rows = {}
    with open(dump) as f:
        for line in f:
            d = json.loads(line)
            rows[d["file"]] = d
    missing = [n for n in files if n not in rows]
    if missing:
        raise SystemExit(f"{dump} lacks {len(missing)} images, e.g. {missing[0]}")
    f1_counts = np.zeros((len(files), 3), np.int64)
    small = np.zeros((len(files), 2), np.int64)
    for i, name in enumerate(files):
        d = rows[name]
        gt_boxes, gt_cls = read_labels(labels_dir / f"{Path(name).stem}.txt", d["w"], d["h"])
        det = np.asarray(d[key], np.float32).reshape(-1, 6)
        cls = det[:, 5].astype(int)
        totals = {k: [0, 0, 0] for k in names}
        add_counts(totals, det[:, :4], det[:, 4], cls, gt_boxes, gt_cls)
        f1_counts[i] = np.sum(list(totals.values()), axis=0)
        found = np.zeros(len(gt_boxes), bool)
        for k in names:
            sel = gt_cls == k
            found[sel] = matched_gt(det[cls == k, :4], det[cls == k, 4], gt_boxes[sel])
        area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        is_small = area < SMALL
        small[i] = (int((found & is_small).sum()), int(is_small.sum()))
    return {"f1": f1_counts, "recall_small": small}


def recall(c):
    return c[..., 0] / np.maximum(c[..., 1], 1)


def f1(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


STAT = {"f1": f1, "recall_small": recall}


def blocks_of(files):
    """block id per file: runs of BLOCK consecutive names that share a prefix"""
    ids, last_prefix, count, block = [], None, 0, -1
    for name in files:
        prefix = re.match(r"[A-Za-z]+", name).group(0)
        if prefix != last_prefix or count == BLOCK:
            block, count, last_prefix = block + 1, 0, prefix
        ids.append(block)
        count += 1
    return np.asarray(ids)


def bootstrap(test, ref, unit_ids, n_boot, rng, stat):
    n_units = unit_ids.max() + 1
    t = np.zeros((n_units, test.shape[1]), np.int64)
    r = np.zeros((n_units, ref.shape[1]), np.int64)
    np.add.at(t, unit_ids, test)
    np.add.at(r, unit_ids, ref)
    diffs = np.empty(n_boot)
    for s in range(0, n_boot, 250):
        draw = rng.integers(0, n_units, (min(250, n_boot - s), n_units))
        diffs[s:s + len(draw)] = stat(t[draw].sum(1)) - stat(r[draw].sum(1))
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--python", required=True, help="evaluate.py --dump output")
    ap.add_argument("--cpp-fp32", required=True)
    ap.add_argument("--cpp-fp16", required=True)
    ap.add_argument("--sahi-dir", default="", help="eval_sahi.py --dump-dir folder")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    root = Path(args.data_root)
    names = dict(enumerate(yaml.safe_load((root / "data.yaml").read_text())["names"]))
    labels = root / "data" / args.split / "labels"
    files = sorted(p.name for p in (root / "data" / args.split / "images").glob("*.jpg"))
    sahi = Path(args.sahi_dir) if args.sahi_dir else None
    dumps = {"python": args.python, "cpp_fp32": args.cpp_fp32, "cpp_fp16": args.cpp_fp16,
             "sahi_greedy": str(sahi / "baseline_sahi.jsonl") if sahi else "",
             "sahi_nms": str(sahi / "baseline_sahi_nms_iou.jsonl") if sahi else ""}
    units = {"image": np.arange(len(files)), "block": blocks_of(files)}

    counts = {}
    for _, _, _, test, ref in COMPARISONS:
        for run in (test, ref):
            dump, key = run.split(":")
            if run not in counts and dumps[dump]:
                counts[run] = per_image_counts(dumps[dump], key, files, labels, names)

    out = {"split": args.split, "n_images": len(files), "n_boot": args.n_boot, "seed": args.seed,
           "n_blocks": int(units["block"].max() + 1), "block_size": BLOCK,
           "value": {m: {run: float(STAT[m](c[m].sum(0))) for run, c in counts.items()} for m in STAT},
           "counts": {run: {m: [int(v) for v in c[m].sum(0)] for m in STAT} for run, c in counts.items()},
           "comparisons": []}
    for metric, group, label, test, ref in COMPARISONS:
        if test not in counts or ref not in counts:
            print("skipped (no dump):", label)
            continue
        row = {"metric": metric, "group": group, "label": label, "test": test, "reference": ref,
               "difference": out["value"][metric][test] - out["value"][metric][ref]}
        for unit, ids in units.items():
            d = bootstrap(counts[test][metric], counts[ref][metric], ids, args.n_boot,
                          np.random.default_rng(args.seed), STAT[metric])
            row[f"ci95_{unit}"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        out["comparisons"].append(row)
        lo, hi = row["ci95_block"]
        print(f"{metric:12s} {label:48s} {row['difference']:+.4f}  block CI [{lo:+.4f}, {hi:+.4f}]")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
        print("wrote", args.json)


if __name__ == "__main__":
    main()
