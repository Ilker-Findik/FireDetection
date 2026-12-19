"""Draw the README figures from the files in results/. No number is typed in by hand.

    python scripts/make_figures.py            # writes assets/*.png
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "assets"

DPI = 200
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#edf4fd"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
FONT = "Segoe UI"
RADIUS_PX = 8  # rounded data end, in output pixels

plt.rcParams.update({"font.family": FONT, "font.size": 11, "text.color": INK, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.linewidth": 0.8, "svg.fonttype": "none"})


def load(name):
    return json.loads((RES / name).read_text())


def header(fig, title, subtitle):
    """title and grey subtitle at the top left; offsets in inches so they hold for any figure height"""
    h = fig.get_figheight()
    fig.text(0.035, 1 - 0.22 / h, title, fontsize=17, fontweight="semibold", va="top")
    fig.text(0.035, 1 - 0.64 / h, subtitle, fontsize=11, color=INK2, va="top", linespacing=1.45)
    return 1 - (0.64 + 0.22 * (subtitle.count("\n") + 1) + 0.2) / h  # y for a legend row below it


def clean(ax, xlabel=""):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, labelpad=8)


def radii(ax):
    """rounded-end radius in data units along x and y"""
    bb = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return RADIUS_PX * abs(x1 - x0) / bb.width, RADIUS_PX * abs(y1 - y0) / bb.height


def hbar(ax, y, x0, x1, h, color, round_end):
    """horizontal bar, square at x0, optionally rounded at x1"""
    w = x1 - x0
    if w <= 0:
        return
    rx, ry = radii(ax)
    if not round_end or w <= rx:
        ax.add_patch(Rectangle((x0, y - h / 2), w, h, facecolor=color, linewidth=0))
        return
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=ry / rx, facecolor=color, linewidth=0))
    ax.add_patch(Rectangle((x0, y - h / 2), w - rx, h, facecolor=color, linewidth=0))


def stacked(ax, rows, colors, gap_px=2.5, h=0.5):
    """rows: list of (y, [segment widths]); a surface gap between segments, rounded last segment"""
    rx, _ = radii(ax)
    gap = gap_px * rx / RADIUS_PX
    for y, segs in rows:
        x = 0.0
        last = max(i for i, v in enumerate(segs) if v > 0)
        for i, (v, c) in enumerate(zip(segs, colors)):
            if v <= 0:
                continue
            start = x + (gap / 2 if i else 0)
            end = x + v - (gap / 2 if i < last else 0)
            if end - start > gap / 2:
                hbar(ax, y, start, end, h, c, round_end=i == last)
            x += v


def legend_row(fig, x, y, items, size=10.5):
    """one row of square swatches with labels, in figure coordinates"""
    renderer = fig.canvas.get_renderer()
    for label, color in items:
        fig.patches.append(Rectangle((x, y - 0.006), 0.011, 0.022, transform=fig.transFigure, facecolor=color,
                                     linewidth=0))
        t = fig.text(x + 0.016, y + 0.005, label, fontsize=size, color=INK2, va="center")
        x += 0.016 + t.get_window_extent(renderer).width / fig.bbox.width + 0.028


def stage_groups(bench):
    """medians grouped into preprocessing, detector A, detector B, the rest"""
    s = bench.get("breakdown_ms") or bench["stages_ms"]
    m = {k: v["median_ms"] for k, v in s.items()}
    if "a_inference" in m:  # Python: Ultralytics predict, timed per model
        return [m["a_preprocess"] + m["b_preprocess"], m["a_inference"], m["b_inference"],
                m["a_postprocess"] + m["b_postprocess"] + m["predict_other"] + m["fusion"]]
    return [m["upload"] + m["preprocess"], m["infer_a"], m["infer_b"],
            m["download"] + m["postprocess"] + m["fusion"]]


STAGES = ["preprocessing and upload", "detector A inference", "detector B inference",
          "postprocessing, NMS and fusion"]


def latency_groups(bench):
    """stage_groups plus a fifth group for runs whose GPU work is timed as one stage (CUDA graph, two streams),
    ordered for drawing: preprocessing, A, B, GPU work as one stage, postprocessing"""
    m = {k: v["median_ms"] for k, v in bench["stages_ms"].items()}
    if "gpu" in m:
        return [0.0, 0.0, 0.0, m["gpu"], m["postprocess"] + m["fusion"]]
    g = stage_groups(bench)
    return [g[0], g[1], g[2], 0.0, g[3]]


def latency_figure():
    runs = [("Python, PyTorch FP32", load("bench_python.json")),
            ("Python, Ultralytics TensorRT FP32", load("bench_python_trt_fp32.json")),
            ("Python, Ultralytics TensorRT FP16", load("bench_python_trt_fp16.json")),
            ("C++, TensorRT FP32", load("bench_cpp_fp32_gpu.json")),
            ("C++, TensorRT FP16", load("bench_cpp_fp16_gpu.json")),
            ("C++, FP16, 2 streams + CUDA graph", load("bench_cpp_fp16_gpu_streams2_graph.json"))]
    e2e = [r["stages_ms"]["end_to_end"] for _, r in runs]
    py, best = e2e[0]["median_ms"], e2e[-1]["median_ms"]
    colors = [SERIES[0], SERIES[1], SERIES[2], SERIES[4], SERIES[3]]
    fig = plt.figure(figsize=(10.5, 6.6), dpi=DPI)
    leg_y = header(fig, f"TensorRT and C++ take the two-detector pipeline from {py:.1f} ms to {best:.1f} ms per frame",
                   f"{runs[0][1]['source']}, {runs[0][1]['frame_size'][0]}x{runs[0][1]['frame_size'][1]}, "
                   f"{runs[0][1]['frames_measured']:,} frames after {runs[0][1]['warmup']} warm-up frames, "
                   f"{runs[0][1]['env']['gpu'].replace('NVIDIA GeForce ', '')}, all runs in one session. "
                   "Segments: median of each stage.\nNumber at the bar end: measured end-to-end median, frame in "
                   "host memory to fused detections (video decode excluded).\nThe Ultralytics and C++ rows run the "
                   "same TensorRT version on engines built from the same models.\nUltralytics replays each engine "
                   "from a CUDA graph; the last C++ row replays all GPU work of a frame from one graph.")
    row2 = leg_y - 0.32 / fig.get_figheight()
    top = row2 - 0.32 / fig.get_figheight()
    ax = fig.add_axes([0.29, 0.11, 0.62, top - 0.11])
    clean(ax, "milliseconds per frame")
    ax.set_xlim(0, py * 1.14)
    ax.set_ylim(len(runs) - 0.4, -0.6)
    ax.set_yticks([])
    stacked(ax, [(i, latency_groups(r)) for i, (_, r) in enumerate(runs)], colors)
    for i, ((name, r), e) in enumerate(zip(runs, e2e)):
        total = sum(latency_groups(r))
        ax.text(max(total, e["median_ms"]) + py * 0.015, i, f"{e['median_ms']:.1f} ms", va="center", fontsize=12,
                fontweight="semibold")
        note = f"p99 {e['p99_ms']:.1f} ms" + ("" if i == 0 else f", {py / e['median_ms']:.1f}x faster")
        ax.text(-0.012, i - 0.11, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=11.5)
        ax.text(-0.012, i + 0.2, note, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, color=INK2)
    items = list(zip(STAGES[:3] + ["all GPU work as one stage", STAGES[3]], colors))
    legend_row(fig, 0.035, leg_y, items[:3])
    legend_row(fig, 0.035, row2, items[3:])
    fig.savefig(OUT / "latency.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def preprocessing_figure():
    runs = [("FP32, letterbox on the CPU", load("bench_cpp_fp32_cpu.json")),
            ("FP32, letterbox CUDA kernel", load("bench_cpp_fp32_gpu.json")),
            ("FP16, letterbox on the CPU", load("bench_cpp_fp16_cpu.json")),
            ("FP16, letterbox CUDA kernel", load("bench_cpp_fp16_gpu.json"))]
    e2e = [r["stages_ms"]["end_to_end"]["median_ms"] for _, r in runs]
    pre = [stage_groups(r)[0] for _, r in runs]
    saved = [e2e[0] - e2e[1], e2e[2] - e2e[3]]
    fig = plt.figure(figsize=(10, 4.9), dpi=DPI)
    leg_y = header(fig, f"The CUDA letterbox kernel saves {min(saved):.1f} to {max(saved):.1f} ms per frame end to end",
           "C++ TensorRT pipeline on fire03.mp4, same frames, same engines; only the place of the letterbox "
           "changes.\nOn the CPU path the frame is letterboxed twice (640 and 416 px) and two float tensors are "
           "uploaded;\non the GPU path the 8-bit frame is uploaded once and one CUDA kernel per detector writes its input.")
    ax = fig.add_axes([0.25, 0.15, 0.66, 0.5])
    clean(ax, "milliseconds per frame")
    ax.set_xlim(0, 13)
    ax.set_ylim(len(runs) - 0.4, -0.6)
    ax.set_yticks([])
    for i in (1, 3):
        ax.axhspan(i - 0.42, i + 0.42, color=BAND, zorder=0, linewidth=0)
    stacked(ax, [(i, stage_groups(r)) for i, (_, r) in enumerate(runs)], SERIES)
    for i, ((name, r), e, p) in enumerate(zip(runs, e2e, pre)):
        ax.text(sum(stage_groups(r)) + 0.15, i, f"{e:.2f} ms", va="center", fontsize=12, fontweight="semibold")
        ax.text(-0.012, i - 0.11, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=11.5)
        ax.text(-0.012, i + 0.2, f"preprocessing and upload {p:.2f} ms", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=10, color=INK2)
    legend_row(fig, 0.035, leg_y, list(zip(STAGES, SERIES)))
    fig.savefig(OUT / "preprocessing.png", dpi=DPI, facecolor="white")
    plt.close(fig)


GREY = "#9c9c9c"
# one colour per configuration, the same in every figure
CONFIG_COLORS = {"b_640": SERIES[0], "baseline_sahi": SERIES[1], "fused": SERIES[2],
                 "baseline_sahi_nms_iou": SERIES[3], "baseline": GREY, "b_416": "#84b9f3"}


def sahi_figure():
    res = load("sahi_vs_p2.json")
    d = res["configs"]
    order = [("baseline", "YOLOv12n baseline, 640 px"),
             ("baseline_sahi", "baseline + SAHI, GREEDYNMM merge"),
             ("baseline_sahi_nms_iou", "baseline + SAHI, NMS merge"),
             ("b_640", "detector B (P2 head), 640 px"),
             ("b_416", "detector B (P2 head), 416 px, as deployed")]
    order = [(k, n) for k, n in order if k in d]
    panels = [("precision", lambda c: c["metrics"]["all"]["precision"], 1.0, "{:.3f}"),
              ("recall, small objects", lambda c: c["recall_by_size"]["small"]["recall"], 1.0, "{:.3f}"),
              ("F1", lambda c: c["metrics"]["all"]["f1"], 1.0, "{:.3f}"),
              ("ms per 1280x720 image", lambda c: c["time_per_image_1280x720"]["median_ms"], None, "{:.0f}")]
    small = d["baseline"]["recall_by_size"]["small"]["total"]
    sahi = [k for k, _ in order if "sahi" in k]
    best_small = max(order, key=lambda kn: d[kn[0]]["recall_by_size"]["small"]["recall"])[0]
    f1 = {k: d[k]["metrics"]["all"]["f1"] for k, _ in order}
    ms = {k: d[k]["time_per_image_1280x720"]["median_ms"] for k, _ in order}
    if best_small in sahi and f1[best_small] < f1["b_640"]:
        title = "SAHI finds the most small objects, but loses more precision than it gains"
    elif best_small == "b_640":
        title = "The P2 head finds more small objects than SAHI, at a fraction of the cost"
    else:
        title = "SAHI and the P2 head on small objects"
    fig = plt.figure(figsize=(12, 5.8), dpi=DPI)
    leg_y = header(fig, title,
                   f"Test split, {res['n_images']:,} images, conf 0.25, IoU 0.5; small objects are under 32x32 px "
                   f"({small:,} boxes).\nSAHI: 640 px slices, overlap 0.2, plus the full-image pass. "
                   f"Time: median per 1280x720 image, Python, FP32.\nSAHI takes "
                   f"{min(ms[k] for k in sahi) / ms['b_640']:.1f} to {max(ms[k] for k in sahi) / ms['b_640']:.1f}x as "
                   f"long as the P2 head at 640 px; at the deployed 416 px the P2 head loses most of its small-object "
                   f"recall.")
    left, width, gap = 0.255, 0.155, 0.03
    n = len(order)
    for j, (ptitle, get, xmax, fmt) in enumerate(panels):
        ax = fig.add_axes([left + j * (width + gap), 0.09, width, 0.52])
        vals = [get(d[k]) for k, _ in order]
        top = xmax or max(vals) * 1.3
        ax.set_xlim(0, top)
        ax.set_ylim(n - 0.4, -0.6)
        clean(ax)
        ax.set_yticks([])
        ax.set_title(ptitle, fontsize=11.5, color=INK, loc="left", pad=10)
        ax.xaxis.set_major_locator(plt.MaxNLocator(2))
        for i, v in enumerate(vals):
            hbar(ax, i, 0, v, 0.52, CONFIG_COLORS[order[i][0]], True)
            ax.text(v + top * 0.03, i, fmt.format(v), va="center", fontsize=10.5)
        if j == 0:
            for i, (_, name) in enumerate(order):
                ax.text(-0.06, i, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=11)
    legend_row(fig, 0.035, leg_y, [("plain YOLOv12n", GREY), ("SAHI, GREEDYNMM", SERIES[1]),
                                   ("SAHI, NMS", SERIES[3]), ("P2 head, 640 px", SERIES[0]),
                                   ("P2 head, 416 px", CONFIG_COLORS["b_416"])])
    fig.savefig(OUT / "sahi-vs-p2.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def operating_points_figure():
    path = RES / "operating_points.json"
    if not path.exists():
        print("skip operating points: results/operating_points.json is missing")
        return
    res = json.loads(path.read_text())
    keys = [k for k in ("baseline", "baseline_sahi", "baseline_sahi_nms_iou", "b_640", "fused") if k in res["configs"]]
    c = res["configs"]
    best = {k: c[k]["best_f1"] for k in keys}
    sahi_best = max(best[k]["f1"] for k in keys if "sahi" in k)
    plain_best = max(best[k]["f1"] for k in keys if "sahi" not in k)
    title = ("Even at its best threshold, SAHI does not reach the F1 of the plain detectors"
             if sahi_best < plain_best else "With its own threshold, SAHI catches up")
    sahi_keys = [k for k in keys if "sahi" in k]
    same_image = len(sahi_keys) == 2 and c[sahi_keys[0]]["image"] == c[sahi_keys[1]]["image"]
    fig = plt.figure(figsize=(12, 6.4), dpi=DPI)
    leg_y = header(fig, title,
                   f"Test split, {res['n_images']:,} images ({res['n_positive_images']:,} with fire or smoke, "
                   f"{res['n_negative_images']:,} without). The detections at conf 0.25 are filtered at higher "
                   f"thresholds, no new inference.\nThe sweep runs on the test split itself, so every row's best "
                   f"threshold is optimistic alike: a robustness check of the conf 0.25 ranking, not a tuned "
                   f"operating point.\n"
                   + ("Right: the two SAHI merges keep the same highest score per image, so their curves coincide."
                      if same_image else "Right: one curve per configuration."))
    ax = fig.add_axes([0.07, 0.11, 0.40, 0.50])
    ax2 = fig.add_axes([0.57, 0.11, 0.40, 0.50])
    for a in (ax, ax2):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.grid(color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=6)
    for k in keys:
        col = CONFIG_COLORS[k]
        t = [b["threshold"] for b in c[k]["box"]]
        ax.plot(t, [b["f1"] for b in c[k]["box"]], color=col, linewidth=1.6, solid_capstyle="round")
        ax.plot(best[k]["threshold"], best[k]["f1"], "o", color=col, markersize=6.5, markeredgecolor="white",
                markeredgewidth=1.5, zorder=3)
        fa = [i["false_alarm_rate"] for i in c[k]["image"]]
        dr = [i["detection_rate"] for i in c[k]["image"]]
        ax2.plot(fa, dr, color=col, linewidth=1.6, solid_capstyle="round")
        ax2.plot(fa[0], dr[0], "o", color=col, markersize=6.5, markeredgecolor="white", markeredgewidth=1.5,
                 zorder=3)
    ax.set_title("box level: F1 by confidence threshold (dot: best)", fontsize=11.5, loc="left", pad=10)
    ax.set_xlabel("confidence threshold", labelpad=8)
    ax.set_ylabel("F1", labelpad=8)
    ax2.set_title("image level: alarm on any box (dot: conf 0.25)", fontsize=11.5, loc="left", pad=10)
    ax2.set_xlabel("false-alarm rate, images without fire or smoke", labelpad=8)
    ax2.set_ylabel("detection rate, images with fire or smoke", labelpad=8)
    labels = {"baseline": "YOLOv12n baseline", "baseline_sahi": "SAHI, GREEDYNMM", "baseline_sahi_nms_iou": "SAHI, NMS",
              "b_640": "P2 head, 640 px", "fused": "fused pipeline (deployed)"}
    items = [(f"{labels[k]}: best F1 {best[k]['f1']:.3f}", CONFIG_COLORS[k]) for k in keys]
    legend_row(fig, 0.035, leg_y, items[:3], size=10.5)
    legend_row(fig, 0.035, leg_y - 0.32 / fig.get_figheight(), items[3:], size=10.5)
    fig.savefig(OUT / "operating-points.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def training_figure():
    runs = [("detector A, YOLO26n", "detector_a"), ("detector B, YOLOv12n + P2", "detector_b"),
            ("baseline, YOLOv12n", "baseline")]
    curves, args = [], []
    for name, key in runs:
        with open(RES / "train" / key / "results.csv") as f:
            rows = list(csv.DictReader(f))
        curves.append((name, [int(r["epoch"]) for r in rows], [float(r["metrics/mAP50-95(B)"]) for r in rows]))
        args.append(dict(line.split(": ", 1) for line in (RES / "train" / key / "args.yaml").read_text().splitlines()
                         if ": " in line))
    same = {k: args[0][k] for k in ("imgsz", "batch", "seed") if all(a[k] == args[0][k] for a in args)}
    still_best = all(max(m) == m[-1] for _, _, m in curves)
    fig = plt.figure(figsize=(10, 5.0), dpi=DPI)
    leg_y = header(fig, "All three detectors were still improving when training stopped" if still_best else
                   "Validation mAP50-95 during training",
                   f"Validation mAP50-95 after every epoch; {same.get('imgsz', '?')} px, batch "
                   f"{same.get('batch', '?')}, seed {same.get('seed', '?')}, deterministic. The last epoch is the "
                   f"best epoch for {'all three runs' if still_best else 'some runs'},\nso longer training is an "
                   "open lever. Model choices used the validation split only.")
    ax = fig.add_axes([0.08, 0.12, 0.88, 0.56])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    for (name, ep, m), c in zip(curves, SERIES):
        ax.plot(ep, m, color=c, linewidth=1.6, solid_capstyle="round", solid_joinstyle="round")
        ax.plot(ep[-1], m[-1], "o", color=c, markersize=6.5, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlabel("epoch", labelpad=8)
    ax.set_ylabel("mAP50-95 (validation)", labelpad=8)
    ax.set_xlim(0.5, max(max(e) for _, e, _ in curves) + 0.5)
    legend_row(fig, 0.035, leg_y, [(f"{n}: {m[-1]:.3f} at epoch {e[-1]}", c)
                                   for (n, e, m), c in zip(curves, SERIES)])
    fig.savefig(OUT / "training.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def forest_figure():
    path = RES / "bootstrap_f1.json"
    if not path.exists():
        print("skip forest: results/bootstrap_f1.json is missing")
        return
    b = json.loads(path.read_text())
    rows = [r for r in b["comparisons"] if r.get("metric", "f1") == "f1"]
    groups = []
    for r in rows:
        if not groups or groups[-1][0] != r["group"]:
            groups.append((r["group"], []))
        groups[-1][1].append(r)
    n_lines = sum(1 + len(g) for _, g in groups)
    top_in, bottom_in = 1.75, 0.95
    fig = plt.figure(figsize=(11, top_in + bottom_in + 0.42 * n_lines), dpi=DPI)
    fused = next(r for r in rows if r["test"] == "python:fused" and r["reference"] == "python:baseline")
    title = ("Two detectors and a fusion score no better than one plain YOLOv12n"
             if fused["difference"] < 0 else "What each choice changes in test F1")
    header(fig, title,
           f"Test split, {b['n_images']:,} images, F1 at conf 0.25 and IoU 0.5. Each row compares two "
           f"configurations scored on the same images;\nintervals from a paired bootstrap "
           f"({b['n_boot']:,} resamples) over blocks of {b['block_size']} consecutive frames "
           f"({b['n_blocks']} blocks), so near-duplicate video frames resample together.")
    plot_h = 0.42 * n_lines / fig.get_figheight()
    bottom = bottom_in / fig.get_figheight()
    ax = fig.add_axes([0.40, bottom, 0.33, plot_h])
    lo = min(r["ci95_block"][0] for r in rows)
    hi = max(r["ci95_block"][1] for r in rows)
    pad = (hi - lo) * 0.08
    ax.set_xlim(min(lo - pad, -pad), max(hi + pad, pad))
    ax.set_ylim(n_lines - 0.5, -0.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#9c9c9c", linewidth=1.2, zorder=1)
    ax.set_xlabel("paired difference in F1 (test minus reference)", labelpad=8)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.2f}"))
    fig.text(0.755, bottom + plot_h + 0.01, "difference  [95% CI]", fontsize=10.5, color=INK2, va="bottom")
    y = 0
    to_fig = ax.transData
    for gname, items in groups:
        yf = fig.transFigure.inverted().transform(to_fig.transform((0, y)))[1]
        fig.text(0.035, yf, gname, fontsize=11.5, fontweight="semibold", va="center")
        y += 1
        for r in items:
            yf = fig.transFigure.inverted().transform(to_fig.transform((0, y)))[1]
            c_lo, c_hi = r["ci95_block"]
            excl = c_hi < 0 or c_lo > 0
            ax.plot([c_lo, c_hi], [y, y], color=SERIES[0], linewidth=2.2, solid_capstyle="round", zorder=2)
            ax.plot(r["difference"], y, "o", color=SERIES[0], markersize=7.5, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3)
            fig.text(0.055, yf, r["label"], fontsize=11, color=INK if excl else INK2, va="center")
            fig.text(0.755, yf, f"{r['difference']:+.4f}  [{c_lo:+.4f}, {c_hi:+.4f}]", fontsize=10.5,
                     color=INK if excl else INK2, va="center",
                     fontweight="semibold" if excl else "normal")
            y += 1
    fig.text(0.035, 0.025, "Bold rows: the interval excludes zero. Intervals over single images are in "
                           "results/bootstrap_f1.json and the README table.", fontsize=9.5, color=INK2)
    fig.savefig(OUT / "decisions-f1.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    latency_figure()
    preprocessing_figure()
    sahi_figure()
    training_figure()
    operating_points_figure()
    forest_figure()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
