"""Check that the C++ CUDA letterbox produces the same input tensor as Ultralytics.

Runs `test_preprocess --dump` (cpp/tests) on N evenly spaced images, then builds the tensor the
Ultralytics predictor feeds the model (predictor.preprocess, on the GPU, as in main.py: detector A
at 640 px, detector B at 416 px) and compares the two bit for bit.

    python scripts/check_preprocess.py --exe cpp/build/trt/test_preprocess.exe \
        --images <data root>/data/test/images
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True, help="test_preprocess executable")
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model-a", default=str(ROOT / "models/detector_a_yolo26n.pt"))
    ap.add_argument("--model-b", default=str(ROOT / "models/detector_b_yolo12n_p2.pt"))
    ap.add_argument("--json", default=str(ROOT / "results/preprocess_check.json"))
    args = ap.parse_args()

    files = sorted(Path(args.images).glob("*.jpg"))
    images = files[:: max(1, len(files) // args.n)][: args.n]
    models = ((640, YOLO(args.model_a)), (416, YOLO(args.model_b)))
    sizes = {}
    total = {s: {"images": 0, "identical": 0, "values": 0, "values_differ": 0, "max_abs_diff": 0.0}
             for s, _ in models}
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([args.exe, "--dump", tmp, *map(str, images)], check=True)
        for p in images:
            frame = cv2.imread(str(p))
            sizes[f"{frame.shape[1]}x{frame.shape[0]}"] = sizes.get(f"{frame.shape[1]}x{frame.shape[0]}", 0) + 1
            for size, model in models:
                model.predict(frame, imgsz=size, conf=0.25, verbose=False, device=0, rect=False)
                ref = model.predictor.preprocess([frame]).float().cpu().numpy()
                got = np.fromfile(Path(tmp) / f"{p.stem}_{size}.bin", dtype=np.float32).reshape(ref.shape)
                differ = ref.view(np.uint32) != got.view(np.uint32)
                t = total[size]
                t["images"] += 1
                t["identical"] += int(not differ.any())
                t["values"] += ref.size
                t["values_differ"] += int(differ.sum())
                t["max_abs_diff"] = max(t["max_abs_diff"], float(np.abs(ref - got).max()))
    report = {"images": len(images), "selection": "every k-th of the sorted test images",
              "image_sizes": dict(sorted(sizes.items(), key=lambda kv: -kv[1])),
              "reference": "Ultralytics predictor.preprocess on CUDA (rect=False)",
              "tested": "cpp GpuPreprocessor (preprocess.cu)", "by_input_size": {str(k): v for k, v in total.items()},
              "env": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                      "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0)}}
    Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["by_input_size"], indent=2))


if __name__ == "__main__":
    main()
