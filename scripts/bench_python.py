"""Time the Python pipeline (main.py) on a video, under the same rules as fire_trt.

The models are .pt files (PyTorch) by default; Ultralytics TensorRT engines (.engine) run through
the same code, with --pipeline and --precision naming the run in the JSON file.

End-to-end time per frame runs from the decoded frame in host memory to the fused detections
in host memory (both detectors, NMS, fusion), with torch.cuda.synchronize() before the clock
stops. Decoding is timed separately. 50 warmup frames, then at least 500 measured frames; a
short video is replayed, and the detection dump keeps the first pass only.

The breakdown splits the same time into the two predict calls, using the per-stage times Ultralytics
records itself (Results.speed, synchronized on the GPU), and the fusion; "predict_other" is the rest
of the two predict calls (source setup, Results objects).

    python scripts/bench_python.py --source demo.mp4 --json results/latency_python.json
    python scripts/bench_python.py --source demo.mp4 --model-a a.engine --model-b b.engine \
        --pipeline python_ultralytics_trt --precision fp16 --json results/bench_python_trt_fp16.json
"""

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import fuse, load_models, run_detectors  # noqa: E402


def stats(v):
    v = np.asarray(v, dtype=np.float64)
    return {"median_ms": float(np.percentile(v, 50)), "p99_ms": float(np.percentile(v, 99)),
            "mean_ms": float(v.mean())}


def rows(boxes, scores, classes):
    return [[float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), int(c)]
            for b, s, c in zip(np.asarray(boxes).reshape(-1, 4), scores, classes)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--model-a", default=str(ROOT / "models/detector_a_yolo26n.pt"))
    ap.add_argument("--model-b", default=str(ROOT / "models/detector_b_yolo12n_p2.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-frames", type=int, default=500)
    ap.add_argument("--json", default="")
    ap.add_argument("--dump", default="")
    ap.add_argument("--pipeline", default="python_pytorch", help="name of the run in the JSON file")
    ap.add_argument("--precision", default="fp32", help="precision of the models, recorded in the JSON file")
    args = ap.parse_args()

    model_a, model_b, names, smoke_id = load_models(args.model_a, args.model_b)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    dump = open(args.dump, "w") if args.dump else None
    t_decode, t_e2e = [], []
    parts = {k: [] for k in ("a_preprocess", "a_inference", "a_postprocess",
                             "b_preprocess", "b_inference", "b_postprocess", "predict_other", "fusion")}
    frame_idx, first_pass, size = 0, True, None
    while True:
        td0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            if len(t_e2e) < args.min_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                first_pass = False
            if not ok:
                break
        td1 = time.perf_counter()
        size = (frame.shape[1], frame.shape[0])

        t0 = time.perf_counter()
        per_model = run_detectors(frame, model_a, model_b, args.conf)
        tm = time.perf_counter()
        boxes, scores, classes = fuse(per_model, frame.shape, smoke_id)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        if frame_idx >= args.warmup:
            t_decode.append((td1 - td0) * 1e3)
            t_e2e.append((t1 - t0) * 1e3)
            speeds = {}
            for key, model in (("a", model_a), ("b", model_b)):
                sp = model.predictor.results[0].speed
                for stage in ("preprocess", "inference", "postprocess"):
                    speeds[f"{key}_{stage}"] = sp[stage]
            for k, v in speeds.items():
                parts[k].append(v)
            parts["predict_other"].append((tm - t0) * 1e3 - sum(speeds.values()))
            parts["fusion"].append((t1 - tm) * 1e3)
        if first_pass and dump:
            dump.write(json.dumps({"frame": frame_idx, "w": size[0], "h": size[1],
                                   "adler32": zlib.adler32(np.ascontiguousarray(frame).tobytes()),
                                   "a": rows(*per_model[0]), "b": rows(*per_model[1]),
                                   "fused": rows(boxes, scores, classes)}) + "\n")
        frame_idx += 1
    if dump:
        dump.close()

    s = {"decode": stats(t_decode), "end_to_end": stats(t_e2e)}
    breakdown = {k: stats(v) for k, v in parts.items()}
    print(f"{frame_idx} frames, {args.warmup} warmup, {len(t_e2e)} measured, {size[0]}x{size[1]}")
    for k, v in s.items():
        print(f"{k:12s} median {v['median_ms']:.3f} ms  p99 {v['p99_ms']:.3f} ms  mean {v['mean_ms']:.3f} ms")
    if args.json:
        out = {
            "pipeline": args.pipeline,
            "precision": args.precision,
            "source": Path(args.source).name,
            "frame_size": list(size),
            "frames_total": frame_idx,
            "warmup": args.warmup,
            "frames_measured": len(t_e2e),
            "conf": args.conf,
            "models": {"a": Path(args.model_a).name, "b": Path(args.model_b).name},
            "stages_ms": s,
            "breakdown_ms": breakdown,
            "timing": "end_to_end: frame in host memory to fused detections in host memory, excluding decode, "
                      "drawing and encoding; time.perf_counter with torch.cuda.synchronize",
            "env": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(), "ultralytics": ultralytics.__version__,
                    "opencv": cv2.__version__, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                    "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "tensorrt": sys.modules["tensorrt"].__version__ if "tensorrt" in sys.modules else None},
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
        print("wrote", args.json)


if __name__ == "__main__":
    main()
