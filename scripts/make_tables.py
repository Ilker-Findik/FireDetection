"""Fill the README tables from the files in results/.

Every table in README.md sits between <!-- table:NAME --> and <!-- /table:NAME -->. This script
rebuilds each one from the JSON and CSV files in results/, so no number in a table is typed by hand.

    python scripts/make_tables.py            # rewrite README.md
    python scripts/make_tables.py --check    # exit 1 if README.md is out of date
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load(name):
    return json.loads((RES / name).read_text())


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ms(v):
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}"


def pct(v):
    return f"{100 * v:.2f}%"


CPP_MODES = [("", "one stream"), ("_streams2", "two streams"), ("_graph", "CUDA graph"),
             ("_streams2_graph", "two streams + CUDA graph")]


def latency():
    py = load("bench_python.json")["stages_ms"]["end_to_end"]
    ultra = {p: load(f"bench_python_trt_{p}.json")["stages_ms"]["end_to_end"] for p in ("fp32", "fp16")}
    rows = [["Python + PyTorch, FP32", "Ultralytics (CPU)", ms(py["median_ms"]), ms(py["p99_ms"]), "1.00x", ""]]
    for prec in ("fp32", "fp16"):
        u = ultra[prec]
        rows.append([f"Python + Ultralytics TensorRT, {prec.upper()}", "Ultralytics (CPU)", ms(u["median_ms"]),
                     ms(u["p99_ms"]), f"{py['median_ms'] / u['median_ms']:.2f}x", "1.00x"])
    runs = [(prec, "cpu", "", "OpenCV (CPU)") for prec in ("fp32", "fp16")]
    runs += [(prec, "gpu", tag, "CUDA kernel") for tag, _ in CPP_MODES for prec in ("fp32", "fp16")]
    for prec, pre, tag, label in runs:
        e = load(f"bench_cpp_{prec}_{pre}{tag}.json")["stages_ms"]["end_to_end"]
        mode = dict(CPP_MODES)[tag]
        rows.append([f"C++ + TensorRT, {prec.upper()}, {mode}", label, ms(e["median_ms"]), ms(e["p99_ms"]),
                     f"{py['median_ms'] / e['median_ms']:.2f}x", f"{ultra[prec]['median_ms'] / e['median_ms']:.2f}x"])
    return table(["Pipeline", "Preprocessing", "Median (ms)", "p99 (ms)", "Speed-up over PyTorch",
                  "Speed-up over Ultralytics TensorRT, same precision"], rows)


def cpp_stages():
    runs = {p: load(f"bench_cpp_{p}_gpu.json")["stages_ms"] for p in ("fp32", "fp16")}
    labels = [("upload", "Frame upload (pinned host to device)"), ("preprocess", "Letterbox, both sizes (CUDA)"),
              ("infer_a", "Detector A, 640 px"), ("infer_b", "Detector B, 416 px"),
              ("download", "Outputs to host"), ("postprocess", "Decode and NMS, both models (CPU)"),
              ("fusion", "Fusion (CPU)"), ("end_to_end", "**End to end**"), ("decode", "Video decode (not in end to end)")]
    rows = [[label] + [ms(runs[p][k][s]) for p in ("fp32", "fp16") for s in ("median_ms", "p99_ms")]
            for k, label in labels]
    return table(["Stage", "FP32 median", "FP32 p99", "FP16 median", "FP16 p99"], rows)


def python_stages():
    runs = [("PyTorch FP32", load("bench_python.json")), ("Ultralytics TensorRT FP32", load("bench_python_trt_fp32.json")),
            ("Ultralytics TensorRT FP16", load("bench_python_trt_fp16.json"))]
    labels = [("a_preprocess", "Detector A preprocess"), ("a_inference", "Detector A inference"),
              ("a_postprocess", "Detector A postprocess"), ("b_preprocess", "Detector B preprocess"),
              ("b_inference", "Detector B inference"), ("b_postprocess", "Detector B postprocess"),
              ("predict_other", "Rest of the two predict calls"), ("fusion", "Fusion")]
    rows = [[label] + [ms(r["breakdown_ms"][k]["median_ms"]) for _, r in runs] for k, label in labels]
    rows.append(["**End to end**"] + [ms(r["stages_ms"]["end_to_end"]["median_ms"]) for _, r in runs])
    return table(["Stage (Python), median ms"] + [n for n, _ in runs], rows)


def preprocessing():
    rows = []
    for prec in ("fp32", "fp16"):
        for pre, label in (("cpu", "OpenCV (CPU), then upload of both float tensors"),
                           ("gpu", "Upload of the frame, then the CUDA kernel")):
            s = load(f"bench_cpp_{prec}_{pre}.json")["stages_ms"]
            rows.append([f"{prec.upper()} run", label, ms(s["preprocess"]["median_ms"]), ms(s["upload"]["median_ms"]),
                         ms(s["preprocess"]["median_ms"] + s["upload"]["median_ms"]), ms(s["end_to_end"]["median_ms"])])
    return table(["Run", "Path", "Preprocess median (ms)", "Upload median (ms)", "Sum (ms)", "End to end median (ms)"],
                 rows)


def trtexec():
    rows = []
    for name, e in load("trtexec.json")["engines"].items():
        rows.append([name.replace(".engine", ""), e["precision"].upper(), ms(e["gpu_compute_ms"]["median"]),
                     ms(e["gpu_compute_ms"]["p99"]), f"{e['engine_mb']:.1f} MB"])
    return table(["Engine", "Precision", "GPU compute median (ms)", "p99 (ms)", "Size"], rows)


def onnx():
    rows = []
    for m in load("onnx_check.json")["models"].values():
        c = m["check"]
        rows.append([m["file"], "x".join(map(str, m["inputs"]["images"])), "x".join(map(str, m["outputs"]["output0"])),
                     m["opset"], f"{c['max_abs_diff_box_px']:.4f}", f"{c['max_abs_diff_score']:.1e}",
                     f"{c['images_with_same_candidates_at_conf_0.25']}/{c['images']}"])
    return table(["ONNX file", "Input", "Output", "Opset", "Max box diff (px)", "Max score diff",
                  "Images with the same candidates"], rows)


def preprocess_check():
    d = load("preprocess_check.json")
    rows = [[f"{s} px", f"{v['identical']}/{v['images']}", f"{v['values_differ']:,} of {v['values']:,}",
             f"{v['max_abs_diff']:g}"] for s, v in d["by_input_size"].items()]
    return table(["Input size", "Images with identical tensors", "Values that differ", "Max abs diff"], rows)


def fidelity():
    rows = []
    for f, label in (("fidelity_video_cpp_fp32_vs_python.json", "C++ FP32 vs Python FP32"),
                     ("fidelity_video_fp16_vs_fp32.json", "C++ FP16 vs C++ FP32"),
                     ("fidelity_video_cpp_fp16_vs_python.json", "C++ FP16 vs Python FP32"),
                     ("fidelity_video_ultra_trt_fp32_vs_python.json", "Ultralytics TensorRT FP32 vs Python FP32"),
                     ("fidelity_video_ultra_trt_fp16_vs_python.json", "Ultralytics TensorRT FP16 vs Python FP32")):
        d = load(f)
        for stage, name in (("a", "detector A"), ("b", "detector B"), ("fused", "fused output")):
            s = d["stages"][stage]
            rows.append([label, name, s["reference_detections"], s["test_detections"], pct(s["matched_share"]),
                         pct(s["changed_share"]), pct(s["identical_frame_share"])])
    return table(["Comparison", "Stage", "Reference detections", "Test detections", "Matched", "Changed",
                  "Identical frames"], rows)


def fidelity_modes():
    d = load("fidelity_video_cpp_streams_graph_vs_stream1.json")["runs"]
    rows = []
    for v in d.values():
        f = v["comparison"]["stages"]["fused"]
        rows.append([f"`{v['flags']}`", v["precision"], f["reference_detections"], f["test_detections"],
                     pct(f["matched_share"]), pct(f["identical_frame_share"]),
                     "yes" if v["byte_identical_dump"] else "no"])
    return table(["C++ mode, against one stream without a graph", "Precision", "Reference detections (fused)",
                  "Test detections (fused)", "Matched", "Identical frames", "Dump byte-identical"], rows)


def trtexec_graph():
    runs = load("trtexec_cuda_graph.json")["runs"]
    by = {(r["engines"], r["detector"], r["precision"], r["cuda_graph"]): r["gpu_compute_ms"] for r in runs}
    rows = []
    for (eng, det, prec, graph), t in by.items():
        if graph:
            continue
        g = by[(eng, det, prec, True)]
        rows.append(["detector " + det.upper(), {"fire_trt": "build_engines.py (trtexec)",
                                                  "ultralytics": "Ultralytics export"}[eng], prec.upper(),
                     ms(t["median"]), ms(g["median"]), f"{t['median'] / g['median']:.1f}x"])
    rows.sort(key=lambda r: (r[2] != "FP16", r[0], r[1]))
    return table(["Engine", "Built by", "Precision", "GPU compute median, kernels launched one by one (ms)",
                  "Replayed from a CUDA graph (ms)", "Ratio"], rows)


def prf_row(label, a):
    return [label, f"{a['precision']:.4f}", f"{a['recall']:.4f}", f"{a['f1']:.4f}", a["tp"], a["fp"], a["fn"]]


def cpp_test():
    rows = [prf_row("Python + PyTorch, FP32", load("eval_test.json")["pipeline"]["fused"]["all"])]
    for prec in ("fp32", "fp16", "int8"):
        if (RES / f"eval_test_cpp_{prec}.json").exists():
            rows.append(prf_row(f"C++ + TensorRT, {prec.upper()}",
                                load(f"eval_test_cpp_{prec}.json")["pipeline"]["fused"]["all"]))
    for prec in ("fp32", "fp16"):
        if (RES / f"eval_test_python_trt_{prec}.json").exists():
            rows.insert(1, prf_row(f"Python + Ultralytics TensorRT, {prec.upper()}",
                                   load(f"eval_test_python_trt_{prec}.json")["pipeline"]["fused"]["all"]))
    return table(["Fused output on the test split", "Precision", "Recall", "F1", "TP", "FP", "FN"], rows)


def accuracy():
    p = load("eval_test.json")["pipeline"]
    labels = [("detector A", "Detector A (YOLO26n), 640 px"), ("detector B", "Detector B (YOLOv12n + P2), 416 px"),
              ("fused", "**Fused A + B (the pipeline)**"), ("fused, no smoke filter", "Fused, without the smoke filter"),
              ("detector B, 640 px", "Detector B, 640 px, alone"),
              ("YOLOv12n baseline, 640 px", "YOLOv12n baseline, 640 px, alone")]
    return table(["Configuration", "Precision", "Recall", "F1", "TP", "FP", "FN"],
                 [prf_row(label, p[k]["all"]) for k, label in labels])


def detectors():
    d = load("eval_test.json")["detectors"]
    rows = [[k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['mAP50']:.3f}", f"{v['mAP50-95']:.3f}"]
            for k, v in d.items()]
    return table(["Detector (Ultralytics val, test split)", "Precision", "Recall", "mAP50", "mAP50-95"], rows)


def training():
    rows = []
    for run, label in (("detector_a", "Detector A, YOLO26n"), ("detector_b", "Detector B, YOLOv12n + P2"),
                       ("baseline", "Baseline, YOLOv12n")):
        recs = list(csv.DictReader(open(RES / "train" / run / "results.csv")))
        best = max(recs, key=lambda r: float(r["metrics/mAP50-95(B)"]))
        t = json.loads((RES / "train" / run / "train_time.json").read_text())
        rows.append([label, t["epochs"], f"{t['wall_clock_s'] / 3600:.2f} h", int(float(best["epoch"])),
                     f"{float(best['metrics/precision(B)']):.3f}", f"{float(best['metrics/recall(B)']):.3f}",
                     f"{float(best['metrics/mAP50(B)']):.3f}", f"{float(best['metrics/mAP50-95(B)']):.3f}"])
    return table(["Model", "Epochs", "Training time", "Best epoch", "Val precision", "Val recall", "Val mAP50",
                  "Val mAP50-95"], rows)


def sahi():
    d = load("sahi_vs_p2.json")
    rows = []
    order = ["baseline", "baseline_sahi", "baseline_sahi_nms_iou", "b_640", "b_416"]
    for c in [d["configs"][k] for k in order if k in d["configs"]]:
        a, r, t = c["metrics"]["all"], c["recall_by_size"], c["time_per_image_1280x720"]
        rows.append([c["label"], f"{a['precision']:.3f}", f"{a['recall']:.3f}", f"{a['f1']:.3f}",
                     f"{r['small']['recall']:.3f}", f"{r['medium']['recall']:.3f}", f"{r['large']['recall']:.3f}",
                     ms(t["median_ms"]), ms(t["p99_ms"])])
    sizes = d["configs"][next(iter(d["configs"]))]["recall_by_size"]
    head = [f"Recall {s} ({sizes[s]['total']} boxes)" for s in ("small", "medium", "large")]
    return table(["Configuration", "Precision", "Recall", "F1", *head, "ms/image median (1280x720)", "p99"], rows)


def ci(v):
    return f"[{v[0]:+.4f}, {v[1]:+.4f}]"


def bootstrap():
    d = load("bootstrap_f1.json")
    rows = []
    for r in d["comparisons"]:
        excl = r["ci95_block"][1] < 0 or r["ci95_block"][0] > 0
        diff = f"{r['difference']:+.4f}"
        rows.append([r["label"], "F1" if r["metric"] == "f1" else "recall, small objects",
                     f"**{diff}**" if excl else diff, ci(r["ci95_block"]), ci(r["ci95_image"])])
    return table(["Comparison (test minus reference)", "Metric", "Difference",
                  f"95% CI, blocks of {d['block_size']} frames", "95% CI, single images"], rows)


def operating_points():
    d = load("operating_points.json")
    rows = []
    for c in d["configs"].values():
        b0, i0 = c["box"][0], c["image"][0]
        rows.append([c["label"], f"{b0['f1']:.3f}", f"{c['best_f1']['f1']:.3f}", f"{c['best_f1']['threshold']:.2f}",
                     pct(i0["detection_rate"]), pct(i0["false_alarm_rate"])])
    return table(["Configuration", "F1 at conf 0.25", "Best F1 over thresholds", "at conf",
                  f"Image detection rate ({d['n_positive_images']:,} images with fire or smoke)",
                  f"Image false-alarm rate ({d['n_negative_images']:,} images without)"], rows)


TABLES = {"latency": latency, "cpp_stages": cpp_stages, "python_stages": python_stages,
          "preprocessing": preprocessing, "trtexec": trtexec, "onnx": onnx, "preprocess_check": preprocess_check,
          "fidelity": fidelity, "fidelity_modes": fidelity_modes, "trtexec_graph": trtexec_graph,
          "cpp_test": cpp_test, "accuracy": accuracy, "detectors": detectors,
          "training": training, "sahi": sahi, "bootstrap": bootstrap, "operating_points": operating_points}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readme", default=str(ROOT / "README.md"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    text = Path(args.readme).read_text(encoding="utf-8")
    new = text
    for name in re.findall(r"<!-- table:(\w+) -->", text):
        if name not in TABLES:
            raise SystemExit(f"unknown table {name}")
        pattern = re.compile(rf"(<!-- table:{name} -->\n)(?:.*?\n)??(<!-- /table:{name} -->)", re.S)
        new, n = pattern.subn(lambda m: m.group(1) + TABLES[name]() + "\n" + m.group(2), new)
        if n != 1:
            raise SystemExit(f"table {name}: expected one closing marker, found {n} matches")
    if args.check:
        if new != text:
            print("README.md tables are out of date: run python scripts/make_tables.py")
            sys.exit(1)
        print("README.md tables are up to date")
        return
    Path(args.readme).write_text(new, encoding="utf-8", newline="\n")
    print("updated", args.readme)


if __name__ == "__main__":
    main()
