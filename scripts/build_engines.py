"""Build TensorRT engines with trtexec and record its GPU compute time.

For every ONNX file and precision this runs trtexec once: it builds the engine, then times it
(GPU compute time per inference, median and p99, as trtexec reports them). It also writes
"<engine>.json" with the class names from the ONNX metadata, which the C++ app reads.

FP32 engines keep the trtexec default, which allows TF32 for convolutions, the same as the
PyTorch default (torch.backends.cudnn.allow_tf32 = True).

    python scripts/build_engines.py --trtexec D:/dev/tools/TensorRT-10.16.1.11/bin/trtexec.exe
"""

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]
TIMING = ["--warmUp=2000", "--duration=20"]
GPU_COMPUTE = re.compile(
    r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms, "
    r"percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_trtexec(arg):
    if arg:
        return arg
    root = os.environ.get("TENSORRT_ROOT")
    if root:
        return str(Path(root) / "bin" / ("trtexec.exe" if os.name == "nt" else "trtexec"))
    found = shutil.which("trtexec")
    if not found:
        raise SystemExit("trtexec not found: pass --trtexec or set TENSORRT_ROOT")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trtexec", default="")
    ap.add_argument("--onnx", nargs="+", default=[str(ROOT / "models/detector_a_640.onnx"),
                                                   str(ROOT / "models/detector_b_416.onnx")])
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16", "int8"])
    ap.add_argument("--calib-dir", default="", help="folder with <onnx stem>_int8.cache files from "
                    "scripts/calibrate_int8.py (default: next to the ONNX file)")
    ap.add_argument("--out-dir", default=str(ROOT / "models"))
    ap.add_argument("--json", default=str(ROOT / "results/trtexec.json"))
    args = ap.parse_args()

    trtexec = find_trtexec(args.trtexec)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"timing_flags": TIMING, "engines": {}}
    if Path(args.json).exists():
        report = json.loads(Path(args.json).read_text())
        report["timing_flags"] = TIMING

    for onnx_path in map(Path, args.onnx):
        meta = {p.key: p.value for p in onnx.load(str(onnx_path), load_external_data=False).metadata_props}
        names = ast.literal_eval(meta["names"])
        for prec in args.precisions:
            engine = out_dir / f"{onnx_path.stem}_{prec}.engine"
            cmd = [trtexec, f"--onnx={onnx_path}", f"--saveEngine={engine}", *TIMING]
            if prec == "fp16":
                cmd.append("--fp16")
            elif prec == "int8":
                cache = Path(args.calib_dir or onnx_path.parent) / f"{onnx_path.stem}_int8.cache"
                if not cache.exists():
                    raise SystemExit(f"{cache} not found: run scripts/calibrate_int8.py first")
                cmd += ["--int8", "--fp16", f"--calib={cache}"]
            print(" ".join(cmd), flush=True)
            t0 = time.time()
            run = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.time() - t0
            log = engine.with_suffix(".log")
            log.write_text(run.stdout + run.stderr)
            if run.returncode != 0:
                raise SystemExit(f"trtexec failed ({run.returncode}), see {log}")
            m = GPU_COMPUTE.search(run.stdout)
            if not m:
                raise SystemExit(f"no GPU compute time in {log}")
            vals = [float(v) for v in m.groups()]
            version = re.search(r"TensorRT version: ([\d.]+)", run.stdout)
            built = re.search(r"Engine built in ([\d.]+) sec", run.stdout)
            entry = {
                "onnx": onnx_path.name,
                "onnx_sha256": sha256(onnx_path),
                "precision": prec,
                "engine_mb": round(engine.stat().st_size / 2**20, 2),
                "gpu_compute_ms": dict(zip(["min", "max", "mean", "median", "p90", "p95", "p99"], vals)),
                "build_s": float(built.group(1)) if built else None,
                "trtexec_wall_s": round(wall, 1),
                "tensorrt": version.group(1) if version else None,
                "command": " ".join([Path(trtexec).name] + cmd[1:]).replace(str(ROOT) + os.sep, ""),
            }
            report["engines"][engine.name] = entry
            sidecar = {"names": {str(k): v for k, v in names.items()}, "imgsz": ast.literal_eval(meta["imgsz"]),
                       "onnx": onnx_path.name, "onnx_sha256": entry["onnx_sha256"], "precision": prec}
            Path(str(engine) + ".json").write_text(json.dumps(sidecar, indent=2) + "\n")
            print(f"  {engine.name}: GPU compute median {vals[3]:.3f} ms, p99 {vals[6]:.3f} ms", flush=True)

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", args.json)


if __name__ == "__main__":
    main()
