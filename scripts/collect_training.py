"""Copy the small training artifacts into results/train/ and the selected weights into models/.

From every run directory: results.csv, args.yaml, train_time.json and the plots Ultralytics
draws on the val split at the end of training (PR curve, confusion matrix, loss curves). The
weights are best.pt, the epoch with the best val fitness; they go to models/ (not in git) under
release names.

    python scripts/collect_training.py --runs D:/dev/runs/train
"""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"detector_a": "detector_a_yolo26n.pt", "detector_b": "detector_b_yolo12n_p2.pt",
        "baseline": "baseline_yolo12n.pt"}
FILES = ["results.csv", "args.yaml", "train_time.json", "results.svg", "BoxPR_curve.svg",
         "confusion_matrix_normalized.svg"]  # Ultralytics 8.4 draws SVG
MAX_PLOT = 600 * 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="project directory of scripts/train.py")
    ap.add_argument("--only", nargs="*", default=list(RUNS))
    args = ap.parse_args()

    for run in args.only:
        src = Path(args.runs) / run
        if not (src / "train_time.json").exists():
            print(f"{run}: not finished, skipped")
            continue
        dst = ROOT / "results" / "train" / run
        dst.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            f = src / name
            if not f.exists():
                print(f"{run}: no {name}")
                continue
            if f.suffix == ".svg" and f.stat().st_size > MAX_PLOT:
                raise SystemExit(f"{f} is {f.stat().st_size // 1024} KB, larger than expected")
            shutil.copy2(f, dst / name)
        weights = ROOT / "models" / RUNS[run]
        weights.parent.mkdir(exist_ok=True)
        shutil.copy2(src / "weights" / "best.pt", weights)
        t = json.loads((src / "train_time.json").read_text())
        print(f"{run}: copied to {dst.relative_to(ROOT)}, weights {weights.name} "
              f"({weights.stat().st_size / 2**20:.1f} MB), {t}")


if __name__ == "__main__":
    main()
