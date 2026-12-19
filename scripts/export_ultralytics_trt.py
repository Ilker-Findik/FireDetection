"""Build TensorRT engines with Ultralytics' own exporter, to compare with fire_trt on the same engines.

Same models, input sizes, batch 1 and static shapes as the engines fire_trt runs. Ultralytics exports
ONNX and builds the engine with the TensorRT Python API; nms is not set, so YOLO26 keeps the
one-to-many head, as in scripts/export_onnx.py. Each engine is renamed after export so that FP32
and FP16 do not overwrite each other. The JSON file records the TensorRT version, the head
(metadata "end2end") and the input and output shapes read back from each engine.

The TensorRT DLLs must be on PATH (TensorRT-10.x/bin on Windows).

    python scripts/export_ultralytics_trt.py --json results/ultralytics_trt_export.json
"""

import argparse
import json
import time
from pathlib import Path

import tensorrt as trt
import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DETECTORS = [("a", "models/detector_a_yolo26n.pt", 640), ("b", "models/detector_b_yolo12n_p2.pt", 416)]


def read_engine(path):
    """Ultralytics writes a 4-byte length and its JSON metadata in front of the serialized engine"""
    data = Path(path).read_bytes()
    n = int.from_bytes(data[:4], "little", signed=True)
    meta = json.loads(data[4:4 + n].decode("utf-8"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(data[4 + n:])
    io = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        io[name] = {"mode": "input" if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else "output",
                    "shape": list(engine.get_tensor_shape(name)), "dtype": str(engine.get_tensor_dtype(name))}
    return meta, io


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    ap.add_argument("--json", default=str(ROOT / "results/ultralytics_trt_export.json"))
    args = ap.parse_args()

    out = {"tensorrt": trt.__version__, "ultralytics": ultralytics.__version__, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0), "engines": {}}
    for key, pt, size in DETECTORS:
        names = YOLO(ROOT / pt).names
        for prec in args.precisions:
            t0 = time.perf_counter()
            f = YOLO(ROOT / pt).export(format="engine", imgsz=size, half=prec == "fp16", batch=1, dynamic=False,
                                       device=0)
            seconds = time.perf_counter() - t0
            dst = ROOT / "models" / f"detector_{key}_ultra_{prec}.engine"
            Path(f).replace(dst)
            meta, io = read_engine(dst)
            names_engine = {int(k): v for k, v in meta["names"].items()}
            if names_engine != names:
                raise SystemExit(f"class order of {dst.name} {names_engine} differs from {pt} {names}")
            out["engines"][dst.name] = {"source": Path(pt).name, "imgsz": size, "precision": prec,
                                        "end2end": meta.get("end2end"), "names": meta["names"], "io": io,
                                        "bytes": dst.stat().st_size, "export_seconds": round(seconds, 1)}
            print(dst.name, "end2end", meta.get("end2end"), {n: v["shape"] for n, v in io.items()})
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.json)


if __name__ == "__main__":
    main()
