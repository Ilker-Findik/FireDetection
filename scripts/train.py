"""Train detector A, detector B and the YOLOv12n baseline on the published dataset split.

The hyperparameters are the train_args stored in the original checkpoints. Ultralytics keeps
best.pt by validation fitness, so the test split is not touched here.

Example:
    python scripts/train.py --data-root D:/dev/data/smoke-fire-detection-yolo --weights-dir D:/dev/weights
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO

REPO = Path(__file__).resolve().parents[1]

COMMON = dict(
    batch=16, imgsz=640, seed=0, deterministic=True, optimizer="auto", workers=8, patience=100,
    close_mosaic=10, amp=True, cos_lr=False, lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
    warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.0, box=7.5, cls=0.5, dfl=1.5,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.5, bgr=0.0, mosaic=1.0, cutmix=0.0, copy_paste=0.0,
    auto_augment="randaugment", erasing=0.4,
)

RUNS = {
    "detector_a": dict(model="yolo26n.pt", epochs=20, scale=0.8, mixup=0.1),
    "detector_b": dict(model=str(REPO / "configs" / "yolo12n-p2.yaml"), pretrained="yolo12n.pt",
                       epochs=30, scale=0.5, mixup=0.0),
    "baseline": dict(model="yolo12n.pt", epochs=30, scale=0.5, mixup=0.0),
}


def write_data_yaml(data_root, out_dir):
    names = yaml.safe_load((data_root / "data.yaml").read_text())["names"]
    cfg = {"path": str(data_root), "train": "data/train/images", "val": "data/val/images",
           "test": "data/test/images", "names": dict(enumerate(names))}
    out = out_dir / "smoke-fire.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--weights-dir", required=True, type=Path, help="holds yolo26n.pt and yolo12n.pt")
    ap.add_argument("--project", default="D:/dev/runs/train", type=Path)
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--epochs", type=int, help="override, for quick checks only")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the train split, for quick checks only")
    args = ap.parse_args()

    args.project.mkdir(parents=True, exist_ok=True)
    data_yaml = write_data_yaml(args.data_root.resolve(), args.project)

    for name in args.runs:
        cfg = dict(RUNS[name])
        model_path = cfg.pop("model")
        if model_path.endswith(".pt"):
            model_path = str(args.weights_dir / model_path)
        if "pretrained" in cfg:
            cfg["pretrained"] = str(args.weights_dir / cfg["pretrained"])
        if args.epochs:
            cfg["epochs"] = args.epochs

        model = YOLO(model_path)
        start = time.time()
        model.train(data=str(data_yaml), project=str(args.project), name=name, device=0,
                    fraction=args.fraction, **COMMON, **cfg)
        seconds = time.time() - start

        save_dir = Path(model.trainer.save_dir)
        info = {"run": name, "wall_clock_s": round(seconds, 1), "epochs": cfg["epochs"],
                "ultralytics": ultralytics.__version__, "torch": torch.__version__,
                "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                "python": platform.python_version()}
        (save_dir / "train_time.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info))


if __name__ == "__main__":
    main()
