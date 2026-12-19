"""GPU compute time of the fire_trt engines and of Ultralytics' engines, with and without a CUDA graph.

Ultralytics replays each TensorRT engine from one captured CUDA graph; fire_trt launches the
kernels with enqueueV3 on every frame. trtexec times both engine sets both ways (--useCudaGraph),
which separates a difference between the engines from the cost of launching their kernels.
Ultralytics' .engine files start with a 4-byte length and JSON metadata; that header is cut off
into a temporary plan file first.

    python scripts/trtexec_cuda_graph.py --trtexec <TensorRT>/bin/trtexec.exe --json results/trtexec_cuda_graph.json
"""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_COMPUTE = re.compile(
    r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms, "
    r"percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms")
ENGINES = [("fire_trt", "a", "models/detector_a_640_{p}.engine", False),
           ("fire_trt", "b", "models/detector_b_416_{p}.engine", False),
           ("ultralytics", "a", "models/detector_a_ultra_{p}.engine", True),
           ("ultralytics", "b", "models/detector_b_ultra_{p}.engine", True)]
FLAGS = ["--warmUp=2000", "--duration=20"]


def plan_file(path, has_header, tmp):
    if not has_header:
        return path
    data = path.read_bytes()
    n = int.from_bytes(data[:4], "little", signed=True)
    out = Path(tmp) / (path.stem + ".plan")
    out.write_bytes(data[4 + n:])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trtexec", required=True)
    ap.add_argument("--precisions", nargs="+", default=["fp16"])
    ap.add_argument("--json", default=str(ROOT / "results/trtexec_cuda_graph.json"))
    args = ap.parse_args()

    out = {"timing_flags": FLAGS, "runs": []}
    with tempfile.TemporaryDirectory() as tmp:
        for prec in args.precisions:
            for source, det, pattern, header in ENGINES:
                engine = ROOT / pattern.format(p=prec)
                plan = plan_file(engine, header, tmp)
                for graph in (False, True):
                    cmd = [args.trtexec, f"--loadEngine={plan}", *FLAGS] + (["--useCudaGraph"] if graph else [])
                    run = subprocess.run(cmd, capture_output=True, text=True)
                    m = GPU_COMPUTE.search(run.stdout)
                    if run.returncode != 0 or not m:
                        raise SystemExit(f"trtexec failed on {engine.name}:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}")
                    vals = [float(v) for v in m.groups()]
                    out["runs"].append({"engines": source, "detector": det, "precision": prec, "cuda_graph": graph,
                                        "engine": engine.name,
                                        "gpu_compute_ms": dict(zip(["min", "max", "mean", "median", "p90", "p95",
                                                                    "p99"], vals))})
                    print(f"{source:12s} {det} {prec} graph={graph!s:5s} median {vals[3]:.3f} ms  p99 {vals[6]:.3f} ms",
                          flush=True)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.json)


if __name__ == "__main__":
    main()
