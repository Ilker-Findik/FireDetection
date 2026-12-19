"""Write an INT8 entropy calibration cache for each ONNX model.

TensorRT calibrates while it builds an engine. This script builds one INT8 engine per model with
IInt8EntropyCalibrator2 on N evenly spaced validation images (Ultralytics letterbox, RGB, /255)
and keeps only the calibration cache, models/<onnx stem>_int8.cache. scripts/build_engines.py
then passes that cache to trtexec. The engine built here is thrown away.

Validation images only: the test split stays unseen until the evaluation.

    python scripts/calibrate_int8.py --images <data root>/data/val/images --n 500
"""

import argparse
import json
import sys
import time
from pathlib import Path

import tensorrt as trt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_onnx import letterbox_tensor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, images, size, cache_path):
        super().__init__()
        self.images, self.size, self.cache_path, self.i = images, size, Path(cache_path), 0
        self.buf = torch.empty((1, 3, size, size), dtype=torch.float32, device="cuda")

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self.i >= len(self.images):
            return None
        self.buf.copy_(torch.from_numpy(letterbox_tensor(self.images[self.i], self.size)))
        torch.cuda.synchronize()
        self.i += 1
        return [int(self.buf.data_ptr())]

    def read_calibration_cache(self):
        return None  # always calibrate from the images

    def write_calibration_cache(self, cache):
        self.cache_path.write_bytes(cache)


def calibrate(onnx_path, images, cache_path):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    shape = tuple(network.get_input(0).shape)
    if len(shape) != 4 or shape[0] != 1 or shape[2] != shape[3]:
        raise SystemExit(f"expected a square 1x3xSxS input, got {shape}")
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    calib = EntropyCalibrator(images, shape[2], cache_path)
    config.int8_calibrator = calib
    t0 = time.time()
    if builder.build_serialized_network(network, config) is None:
        raise SystemExit(f"INT8 build failed for {onnx_path}")
    return {"imgsz": shape[2], "images_used": calib.i, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", nargs="+", default=[str(ROOT / "models/detector_a_640.onnx"),
                                                   str(ROOT / "models/detector_b_416.onnx")])
    ap.add_argument("--images", required=True, help="validation image directory")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--json", default=str(ROOT / "results/int8_calibration.json"))
    args = ap.parse_args()

    files = sorted(Path(args.images).glob("*.jpg"))
    images = files[:: max(1, len(files) // args.n)][: args.n]
    report = {"calibrator": "IInt8EntropyCalibrator2", "image_dir": Path(args.images).parent.name + "/images",
              "images": len(images), "selection": "every k-th of the sorted file list",
              "tensorrt": trt.__version__, "models": {}}
    for onnx_path in map(Path, args.onnx):
        cache = onnx_path.with_name(f"{onnx_path.stem}_int8.cache")
        info = calibrate(onnx_path, images, cache)
        report["models"][onnx_path.name] = {"cache": cache.name, **info}
        print(onnx_path.name, report["models"][onnx_path.name], flush=True)
    Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", args.json)


if __name__ == "__main__":
    main()
