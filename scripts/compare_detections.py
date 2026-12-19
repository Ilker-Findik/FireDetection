"""Compare two detection dumps frame by frame, e.g. TensorRT FP16 against FP32, or C++ against Python.

A detection of the test dump matches one of the reference dump when the class is the same and
IoU >= 0.9 (one-to-one, highest IoU pairs first). Reported per stage ("a", "b", "fused"):
- matched share: 2 * matched / (reference + test), so 100% means nothing appeared, vanished
  or moved; "changed" is the rest;
- identical frames: frames where every detection on both sides is matched;
- score differences of the matched pairs.

    python scripts/compare_detections.py ref.jsonl test.jsonl --json results/fidelity_fp16_vs_fp32.json
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    frames = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            frames[d.get("file", d["frame"])] = d
    return frames


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match(ref, test, thr):
    """Returns the matched (ref index, test index) pairs."""
    if len(ref) == 0 or len(test) == 0:
        return []
    m = iou(ref[:, :4], test[:, :4])
    m[ref[:, None, 5] != test[None, :, 5]] = -1.0
    pairs = []
    used_r, used_t = set(), set()
    for flat in np.argsort(-m, axis=None, kind="stable"):
        i, j = divmod(int(flat), m.shape[1])
        if m[i, j] < thr:
            break
        if i not in used_r and j not in used_t:
            used_r.add(i)
            used_t.add(j)
            pairs.append((i, j))
    return pairs


def compare(ref, test, key, thr):
    n_ref = n_test = n_match = identical = 0
    score_diff = []
    for k, r in ref.items():
        a = np.asarray(r[key], np.float64).reshape(-1, 6)
        b = np.asarray(test[k][key], np.float64).reshape(-1, 6)
        pairs = match(a, b, thr)
        n_ref += len(a)
        n_test += len(b)
        n_match += len(pairs)
        identical += int(len(pairs) == len(a) == len(b))
        score_diff += [abs(a[i, 4] - b[j, 4]) for i, j in pairs]
    total = n_ref + n_test
    share = 2 * n_match / total if total else 1.0
    return {
        "reference_detections": n_ref,
        "test_detections": n_test,
        "matched": n_match,
        "matched_share": share,
        "changed_share": 1.0 - share,
        "frames": len(ref),
        "identical_frames": identical,
        "identical_frame_share": identical / len(ref) if ref else 1.0,
        "score_abs_diff_mean": float(np.mean(score_diff)) if score_diff else 0.0,
        "score_abs_diff_max": float(np.max(score_diff)) if score_diff else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("test")
    ap.add_argument("--iou", type=float, default=0.9)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    ref, test = load(args.reference), load(args.test)
    if ref.keys() != test.keys():
        raise SystemExit(f"the dumps cover different frames ({len(ref)} vs {len(test)})")
    out = {"reference": Path(args.reference).name, "test": Path(args.test).name, "iou": args.iou, "stages": {}}
    if all("adler32" in d for d in (*ref.values(), *test.values())):
        same = sum(ref[k]["adler32"] == test[k]["adler32"] for k in ref)
        out["frames_with_identical_input"] = same
        print(f"input frames with the same Adler-32 on both sides: {same}/{len(ref)}")
    for key in ("a", "b", "fused"):
        out["stages"][key] = compare(ref, test, key, args.iou)
        s = out["stages"][key]
        print(f"{key:6s} matched {s['matched']}/{s['reference_detections']} ref, {s['test_detections']} test: "
              f"{100 * s['matched_share']:.2f}% matched, {100 * s['identical_frame_share']:.2f}% identical frames")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
        print("wrote", args.json)


if __name__ == "__main__":
    main()
