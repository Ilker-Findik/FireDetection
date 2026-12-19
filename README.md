# Fire and smoke detection on TensorRT

![The C++ TensorRT FP16 pipeline on a wildfire video](assets/demo.gif)

<sub>fire03.mp4 annotated by the C++ TensorRT FP16 pipeline. Red: fire, light blue: smoke.</sub>

**A two-detector YOLO pipeline for fire and smoke, ported from Python to a C++ TensorRT program with a CUDA preprocessing kernel and CUDA graphs. On a laptop RTX 3070 Ti it runs in 2.4 ms per frame instead of 50.5 ms, 5.2 times faster than Ultralytics' own TensorRT export of the same models, and FP16 changes 0.30% of its final detections. Every number on this page was measured on that machine and is generated from the files in [`results/`](results).**

[Main result](#3-main-result-209x-faster-at-the-same-accuracy) · [Keeping the port faithful](#4-keeping-the-port-faithful) · [What did not work](#8-what-did-not-work) · [Build and run](#10-build-and-run) · [Reproduce](#11-reproducing-every-number)

> [!NOTE]
> This is an engineering port and a measurement study, not a new detector. The detectors are two small YOLO models retrained on the public split of a public dataset. The work is the C++ / TensorRT / CUDA inference path, the checks that it reproduces the Python pipeline, and a measured account of which design choices helped and which did not.

## At a glance

| | |
|---|---|
| **Task** | Boxes for `smoke` and `fire` in video frames |
| **Pipeline** | Detector A (YOLO26n, 640 px) and detector B (YOLOv12n with an extra P2 head, 416 px) on every frame, then a four-step hand-written fusion |
| **Port** | C++17 host program, TensorRT 10.16 engines (FP32 and FP16), a CUDA letterbox kernel, all GPU work of a frame replayed from one CUDA graph over two streams, the fusion ported to C++ |
| **Latency** | 50.50 ms (Python, PyTorch) to 2.42 ms (C++, TensorRT FP16, two streams and a CUDA graph), median per frame: 20.9x. Ultralytics' own TensorRT export of the same models: 12.46 ms in FP16, so the C++ program is 5.2x faster at the same precision |
| **Fidelity** | C++ FP32 against Python: 0.13% of the fused detections change. FP16 against FP32: 0.30%. Two streams and the CUDA graph: none, the detection dumps are byte-identical |
| **Preprocessing** | The CUDA letterbox is bit-identical to Ultralytics on 100 of 100 test images at both input sizes, and saves 1.8 to 2.3 ms per frame |
| **Accuracy** | Test F1 of the fused output: 0.716 in Python, 0.717 in C++ FP32, 0.716 in C++ FP16, 0.717 with Ultralytics' TensorRT FP16 export |
| **Negative results** | The fusion of two detectors does not beat one plain YOLOv12n at 640 px (F1 0.716 against 0.723, inside the noise). SAHI slicing lowers F1 to 0.678 or 0.646, depending on the merge, and takes 7 times as long per frame. Two CUDA streams without the graph gain nothing. See [What did not work](#8-what-did-not-work) |
| **Hardware** | Laptop RTX 3070 Ti 8 GB, Ryzen 7 6800H, Windows 11, GPU driver in WDDM mode |

## Contents

1. [The problem and the constraints](#1-the-problem-and-the-constraints)
2. [How the pipeline works](#2-how-the-pipeline-works)
3. [Main result: 20.9x faster at the same accuracy](#3-main-result-209x-faster-at-the-same-accuracy)
4. [Keeping the port faithful](#4-keeping-the-port-faithful)
5. [Accuracy on the test split](#5-accuracy-on-the-test-split)
6. [Small objects: the P2 head against SAHI](#6-small-objects-the-p2-head-against-sahi)
7. [Decisions](#7-decisions)
8. [What did not work](#8-what-did-not-work)
9. [Test setup](#9-test-setup)
10. [Build and run](#10-build-and-run)
11. [Reproducing every number](#11-reproducing-every-number)
12. [What is not claimed](#12-what-is-not-claimed)
13. [Lessons](#13-lessons)
14. [What comes next](#14-what-comes-next)

## 1. The problem and the constraints

A fire camera has to raise an alarm on the first frames that show flames or smoke, often small and far away, and it has to keep up with the video. The Python version of this pipeline runs two detectors and a fusion step per frame through Ultralytics and PyTorch. At 50.5 ms per frame it cannot keep up with 30 fps video on this GPU, and it cannot be shipped as one native program.

| Constraint | What it means here |
|---|---|
| Real time on one consumer GPU | Two detectors per frame have to fit well inside 33 ms (30 fps video) |
| No change in what the system detects | The port must reproduce the Python detections, so every speed-up is checked against the original output, box by box |
| Small objects matter | Early smoke and distant flames are small. Two remedies, a P2 detection head and SAHI slicing, are both measured |
| Every number reproducible | Public data and split, fixed seeds, scripts that write JSON files, README tables and figures generated from those files |

## 2. How the pipeline works

```mermaid
flowchart LR
    F["Video frame<br/>8-bit BGR, host"] -->|"one upload"| G["Frame on the GPU"]
    G --> KA["CUDA letterbox<br/>640 x 640"]
    G --> KB["CUDA letterbox<br/>416 x 416"]
    KA --> EA["TensorRT engine A<br/>YOLO26n"]
    KB --> EB["TensorRT engine B<br/>YOLOv12n + P2 head"]
    EA --> D["Outputs to host"]
    EB --> D
    D --> N["Decode and NMS<br/>per detector, C++"]
    N --> FU["Fusion, 4 steps, C++"]
    FU --> O["Boxes: smoke, fire"]
```

**Detectors.** Both predict the same two classes. The class order (`0 = smoke`, `1 = fire`) is read from each model's own metadata at run time: from the `.pt` file in Python, and in C++ from a JSON file that `build_engines.py` writes next to each engine from the ONNX metadata. It is checked against the dataset, never written into the code.

| | Detector A | Detector B | Baseline (comparison only) |
|---|---|---|---|
| Architecture | YOLO26n | YOLOv12n with an added P2 detection head ([`configs/yolo12n-p2.yaml`](configs/yolo12n-p2.yaml)) | YOLOv12n |
| Detection scales | P3 to P5 (strides 8 to 32) | P2 to P5 (strides 4 to 32) | P3 to P5 |
| Input size in the pipeline | 640 px | 416 px | 640 px |
| Training | 20 epochs | 30 epochs, initialised from `yolo12n.pt` | 30 epochs |

**Fusion.** Pooling the boxes of two detectors leaves errors that plain non-maximum suppression does not remove. `fuse_detections` in [`main.py`](main.py), ported to [`cpp/src/fusion.cpp`](cpp/src/fusion.cpp), removes them in four steps:

1. **Class-wise NMS.** Boxes from both detectors are pooled per class, and NMS runs at IoU 0.45.
2. **Containment suppression.** A small box nested inside a larger one of the same class (intersection at least 75% of the smaller box) can survive NMS. If one box scores more than 0.03 higher, it wins; within that margin the tie is broken by source detector and box size.
3. **Oversized smoke filter.** A smoke box that covers more than 80% of the frame with a confidence below 0.70 is dropped.
4. **Fire/smoke conflict.** When a fire box and a smoke box overlap with IoU of at least 0.6, only the more confident one is kept; on an exact tie, detector A's box is kept.

**Engines.** Both detectors are exported to ONNX (opset 17, batch 1, static shape, simplified) with the raw one-to-many head (ONNX metadata `end2end: False`), so the C++ program decodes the boxes and runs NMS itself. `trtexec` builds one FP32 and one FP16 engine per detector. Engines are tied to the GPU model and the TensorRT version, so they are built locally and never committed.

## 3. Main result: 20.9x faster at the same accuracy

![Per-frame latency: PyTorch, Ultralytics TensorRT and the C++ program](assets/latency.png)

How to read it:

1. **TensorRT does most of the work on the networks, and Ultralytics' own export already gets it.** In PyTorch, detector B takes 25.1 ms and detector A 17.4 ms per frame. Exported to TensorRT by Ultralytics, they take 2.8 and 2.5 ms (FP32), and the Python pipeline runs in 12.8 ms instead of 50.5 ms without a line of C++.
2. **The C++ program removes the work around the networks.** Ultralytics' preprocessing, postprocessing and call overhead take 7.2 to 7.7 ms per frame, with PyTorch or TensorRT underneath. In C++ the same work (upload, letterbox, outputs to host, NMS, fusion) takes about 0.5 ms.
3. **Launching the engines was the largest cost left, and a CUDA graph removes most of it.** Under Windows' WDDM driver, launching an engine's kernels one by one costs more than running them: `trtexec` measures the same engines at a third (FP16) to a half (FP32) of their GPU time when they are replayed from a CUDA graph (details below). Capturing all GPU work of a frame (frame upload, both letterboxes, both engines, outputs to host) into one graph takes the C++ program from 8.67 to 2.85 ms in FP16, and running the two detectors on two streams inside that graph takes it to 2.42 ms.
4. **FP16 pays off once the launches are gone.** On one stream without a graph, FP16 saves 1.5 ms on 10.15 ms. With two streams and a graph it takes the frame from 4.07 to 2.42 ms, 1.7 times faster. FP32 here allows TF32 for convolutions, the default of both PyTorch and `trtexec`, so the FP32 engines already use the tensor cores.
5. **The tail improves more than the median.** p99 drops from 70.1 ms (PyTorch) and 16.5 ms (Ultralytics TensorRT, FP16) to 2.95 ms.

End-to-end latency, median and p99 over 3,218 frames after 50 warm-up frames:

<!-- table:latency -->
| Pipeline | Preprocessing | Median (ms) | p99 (ms) | Speed-up over PyTorch | Speed-up over Ultralytics TensorRT, same precision |
|---|---|---|---|---|---|
| Python + PyTorch, FP32 | Ultralytics (CPU) | 50.50 | 70.06 | 1.00x |  |
| Python + Ultralytics TensorRT, FP32 | Ultralytics (CPU) | 12.85 | 17.09 | 3.93x | 1.00x |
| Python + Ultralytics TensorRT, FP16 | Ultralytics (CPU) | 12.46 | 16.54 | 4.05x | 1.00x |
| C++ + TensorRT, FP32, one stream | OpenCV (CPU) | 11.95 | 16.35 | 4.22x | 1.07x |
| C++ + TensorRT, FP16, one stream | OpenCV (CPU) | 11.01 | 14.71 | 4.59x | 1.13x |
| C++ + TensorRT, FP32, one stream | CUDA kernel | 10.15 | 14.85 | 4.98x | 1.27x |
| C++ + TensorRT, FP16, one stream | CUDA kernel | 8.67 | 10.74 | 5.82x | 1.44x |
| C++ + TensorRT, FP32, two streams | CUDA kernel | 10.04 | 14.30 | 5.03x | 1.28x |
| C++ + TensorRT, FP16, two streams | CUDA kernel | 8.78 | 11.40 | 5.75x | 1.42x |
| C++ + TensorRT, FP32, CUDA graph | CUDA kernel | 4.67 | 5.24 | 10.81x | 2.75x |
| C++ + TensorRT, FP16, CUDA graph | CUDA kernel | 2.85 | 3.46 | 17.70x | 4.37x |
| C++ + TensorRT, FP32, two streams + CUDA graph | CUDA kernel | 4.07 | 4.62 | 12.41x | 3.16x |
| C++ + TensorRT, FP16, two streams + CUDA graph | CUDA kernel | 2.42 | 2.95 | 20.88x | 5.15x |
<!-- /table:latency -->

"End to end" is a frame in host memory to fused detections in host memory, excluding video decoding, drawing and encoding. Python is timed with `time.perf_counter` around synchronised CUDA work, and its breakdown comes from Ultralytics' own per-stage timers. On one stream, the C++ GPU stages are timed one by one with CUDA events; with two streams or a CUDA graph, all GPU work of a frame, from the upload to the outputs in host memory, is timed as one stage with CUDA events around it. All rows come from one session (section 9).

### What the C++ program adds over Ultralytics' own TensorRT export

Ultralytics can export the same two models to TensorRT itself (`model.export(format="engine")`), and its Python pipeline then runs a frame in 12.46 ms in FP16. The C++ program runs it in 2.42 ms with two streams and a CUDA graph: 5.2 times faster at the same precision, with the same TensorRT version (10.16.1.11) and engines built from the same models. On one stream without the graph it is 1.44 times faster (8.67 ms).

The engines are not where the difference comes from. `trtexec` gives Ultralytics' engines and the engines of this port the same GPU time, within 5% of each other (details below), and Ultralytics already replays each engine from its own CUDA graph. The difference is everything around the engines:

- **Pre- and postprocessing.** In Ultralytics, the letterbox, the decode and NMS of both detectors and the Python call overhead take about 7.4 of the 12.5 ms. The C++ program uploads the 8-bit frame once, letterboxes it with one CUDA kernel per detector, and decodes, suppresses and fuses in C++, in about 0.5 ms together.
- **Launches.** On one stream without a graph, the C++ program launched every kernel separately, and its two engines took longer than Ultralytics' (8.05 against 4.60 ms in FP16); it was faster overall only because of the first point. With one graph for all of a frame's GPU work, the whole GPU part, from the upload to the outputs in host memory, takes 2.28 ms.

Ultralytics' TensorRT export keeps the accuracy as well: it changes 0.41% of the fused detections against PyTorch on the video (FP16, section 4), and its test F1 is 0.7167 against 0.7161 (section 5).

<details>
<summary>Stage by stage: C++ (FP32 and FP16), Python, and the engines alone</summary>

C++ on one stream without a graph, where every GPU stage can be timed on its own:

<!-- table:cpp_stages -->
| Stage | FP32 median | FP32 p99 | FP16 median | FP16 p99 |
|---|---|---|---|---|
| Frame upload (pinned host to device) | 0.22 | 0.26 | 0.22 | 0.26 |
| Letterbox, both sizes (CUDA) | 0.087 | 0.34 | 0.088 | 0.36 |
| Detector A, 640 px | 3.90 | 5.71 | 3.18 | 4.31 |
| Detector B, 416 px | 5.65 | 8.54 | 4.87 | 6.29 |
| Outputs to host | 0.088 | 0.14 | 0.088 | 0.13 |
| Decode and NMS, both models (CPU) | 0.094 | 0.14 | 0.090 | 0.12 |
| Fusion (CPU) | 0.005 | 0.010 | 0.005 | 0.009 |
| **End to end** | 10.15 | 14.85 | 8.67 | 10.74 |
| Video decode (not in end to end) | 1.23 | 1.55 | 1.16 | 1.43 |
<!-- /table:cpp_stages -->

Python, per stage, from Ultralytics' timers:

<!-- table:python_stages -->
| Stage (Python), median ms | PyTorch FP32 | Ultralytics TensorRT FP32 | Ultralytics TensorRT FP16 |
|---|---|---|---|
| Detector A preprocess | 1.39 | 1.27 | 1.34 |
| Detector A inference | 17.42 | 2.54 | 1.96 |
| Detector A postprocess | 1.67 | 1.71 | 1.71 |
| Detector B preprocess | 0.90 | 0.69 | 0.86 |
| Detector B inference | 25.05 | 2.81 | 2.64 |
| Detector B postprocess | 1.80 | 1.73 | 1.69 |
| Rest of the two predict calls | 1.60 | 1.48 | 1.50 |
| Fusion | 0.30 | 0.30 | 0.30 |
| **End to end** | 50.50 | 12.85 | 12.46 |
<!-- /table:python_stages -->

GPU compute time of each engine alone, from `trtexec` when the engines were built (no host work, no copies):

<!-- table:trtexec -->
| Engine | Precision | GPU compute median (ms) | p99 (ms) | Size |
|---|---|---|---|---|
| detector_a_640_fp32 | FP32 | 3.58 | 4.44 | 11.5 MB |
| detector_a_640_fp16 | FP16 | 2.78 | 3.71 | 8.3 MB |
| detector_b_416_fp32 | FP32 | 5.08 | 6.58 | 13.6 MB |
| detector_b_416_fp16 | FP16 | 4.37 | 6.31 | 9.4 MB |
<!-- /table:trtexec -->

The same measurement in one later session, for the engines of this port and Ultralytics' engines, with the kernels launched one by one and with the engine replayed from a CUDA graph (`trtexec --useCudaGraph`, `results/trtexec_cuda_graph.json`):

<!-- table:trtexec_graph -->
| Engine | Built by | Precision | GPU compute median, kernels launched one by one (ms) | Replayed from a CUDA graph (ms) | Ratio |
|---|---|---|---|---|---|
| detector A | Ultralytics export | FP16 | 2.92 | 0.95 | 3.1x |
| detector A | build_engines.py (trtexec) | FP16 | 2.96 | 0.99 | 3.0x |
| detector B | Ultralytics export | FP16 | 4.76 | 1.31 | 3.6x |
| detector B | build_engines.py (trtexec) | FP16 | 4.68 | 1.25 | 3.7x |
| detector A | Ultralytics export | FP32 | 3.70 | 1.90 | 1.9x |
| detector A | build_engines.py (trtexec) | FP32 | 3.72 | 1.82 | 2.0x |
| detector B | Ultralytics export | FP32 | 5.36 | 2.10 | 2.6x |
| detector B | build_engines.py (trtexec) | FP32 | 5.46 | 2.20 | 2.5x |
<!-- /table:trtexec_graph -->

</details>

### The CUDA preprocessing kernel

![CPU letterbox against the CUDA kernel](assets/preprocessing.png)

The CPU path letterboxes each frame twice with OpenCV, converts both results to float tensors and uploads 7 MB per frame. The GPU path uploads the 2.8 MB 8-bit frame once, and one kernel launch per detector writes its letterboxed float input. The resize uses precomputed bilinear tap tables that reproduce OpenCV's `INTER_LINEAR` arithmetic, which is what makes the result bit-identical (next section).

<!-- table:preprocessing -->
| Run | Path | Preprocess median (ms) | Upload median (ms) | Sum (ms) | End to end median (ms) |
|---|---|---|---|---|---|
| FP32 run | OpenCV (CPU), then upload of both float tensors | 1.44 | 0.56 | 2.00 | 11.95 |
| FP32 run | Upload of the frame, then the CUDA kernel | 0.087 | 0.22 | 0.31 | 10.15 |
| FP16 run | OpenCV (CPU), then upload of both float tensors | 1.86 | 0.56 | 2.42 | 11.01 |
| FP16 run | Upload of the frame, then the CUDA kernel | 0.088 | 0.22 | 0.31 | 8.67 |
<!-- /table:preprocessing -->

The CPU letterbox is slower during the FP16 run (1.86 ms) than during the FP32 run (1.44 ms); it was also slower in an earlier session with the run order reversed. The likely cause is the laptop's shared CPU and GPU power budget; it was not investigated further, and both values are reported as measured.

## 4. Keeping the port faithful

A faster pipeline is only useful if it detects the same things. Each layer of the port has its own check, and each check writes a file.

| Gate | What is compared | Result | Where |
|---|---|---|---|
| ONNX export | ONNX Runtime against PyTorch, 50 test images per detector | Largest box difference 0.008 px, largest score difference 8e-06, the same candidate boxes on 50 of 50 images | `results/onnx_check.json` |
| CUDA letterbox against Ultralytics | The kernel's input tensors against `predictor.preprocess`, 100 test images | Bit-identical at 640 and 416 px: no value differs | `results/preprocess_check.json` |
| CUDA letterbox against the OpenCV CPU path | `test_preprocess`, 255 test images at both input sizes | 0 of 445,731,840 values differ | CTest |
| C++ fusion against Python | 360 recorded fusion cases, 1,085 boxes | 360 of 360 identical | CTest, `cpp/tests/data` |
| Frame decoding | Adler-32 of every decoded frame and test image, C++ against Python | 3,268 of 3,268 video frames and 4,306 of 4,306 test images identical | the dumps |
| Detections, end to end | Every box of every frame, matched by class and IoU of at least 0.9 | Table below | `results/fidelity_video_*.json` |
| Two streams and the CUDA graph | The detection dumps of `--streams 2`, `--cuda-graph` and both, against one stream without a graph, FP32 and FP16 | Byte-identical dumps, 100% of the boxes matched | `results/fidelity_video_cpp_streams_graph_vs_stream1.json` |

<details>
<summary>The ONNX and letterbox checks in detail</summary>

<!-- table:onnx -->
| ONNX file | Input | Output | Opset | Max box diff (px) | Max score diff | Images with the same candidates |
|---|---|---|---|---|---|---|
| detector_a_640.onnx | 1x3x640x640 | 1x6x8400 | 17 | 0.0077 | 7.7e-06 | 50/50 |
| detector_b_416.onnx | 1x3x416x416 | 1x6x14365 | 17 | 0.0059 | 3.2e-06 | 50/50 |
<!-- /table:onnx -->

<!-- table:preprocess_check -->
| Input size | Images with identical tensors | Values that differ | Max abs diff |
|---|---|---|---|
| 640 px | 100/100 | 0 of 122,880,000 | 0 |
| 416 px | 100/100 | 0 of 51,916,800 | 0 |
<!-- /table:preprocess_check -->

</details>

**Detections on the video.** "Matched" is the share of boxes with a partner of the same class at IoU of at least 0.9 on the other side; "identical frames" are frames where every box on both sides is matched.

<!-- table:fidelity -->
| Comparison | Stage | Reference detections | Test detections | Matched | Changed | Identical frames |
|---|---|---|---|---|---|---|
| C++ FP32 vs Python FP32 | detector A | 7085 | 7085 | 99.79% | 0.21% | 99.42% |
| C++ FP32 vs Python FP32 | detector B | 7994 | 7994 | 99.94% | 0.06% | 99.79% |
| C++ FP32 vs Python FP32 | fused output | 6268 | 6264 | 99.87% | 0.13% | 99.66% |
| C++ FP16 vs C++ FP32 | detector A | 7085 | 7090 | 99.71% | 0.29% | 99.20% |
| C++ FP16 vs C++ FP32 | detector B | 7994 | 8000 | 99.77% | 0.23% | 99.24% |
| C++ FP16 vs C++ FP32 | fused output | 6264 | 6278 | 99.70% | 0.30% | 99.17% |
| C++ FP16 vs Python FP32 | detector A | 7085 | 7090 | 99.82% | 0.18% | 99.54% |
| C++ FP16 vs Python FP32 | detector B | 7994 | 8000 | 99.77% | 0.23% | 99.24% |
| C++ FP16 vs Python FP32 | fused output | 6268 | 6278 | 99.68% | 0.32% | 99.24% |
| Ultralytics TensorRT FP32 vs Python FP32 | detector A | 7085 | 7085 | 99.76% | 0.24% | 99.36% |
| Ultralytics TensorRT FP32 vs Python FP32 | detector B | 7994 | 7989 | 99.92% | 0.08% | 99.66% |
| Ultralytics TensorRT FP32 vs Python FP32 | fused output | 6268 | 6263 | 99.82% | 0.18% | 99.42% |
| Ultralytics TensorRT FP16 vs Python FP32 | detector A | 7085 | 7096 | 99.60% | 0.40% | 98.96% |
| Ultralytics TensorRT FP16 vs Python FP32 | detector B | 7994 | 7997 | 99.79% | 0.21% | 99.30% |
| Ultralytics TensorRT FP16 vs Python FP32 | fused output | 6268 | 6279 | 99.59% | 0.41% | 98.93% |
<!-- /table:fidelity -->

The C++ FP32 pipeline is not bit-identical to Python: TensorRT picks different convolution kernels than PyTorch, and a score next to the 0.25 threshold can flip. Ultralytics' own TensorRT export differs from PyTorch by about as much (0.18% of the fused detections in FP32, against 0.13% for the C++ program). Whether that matters for accuracy is measured, not assumed, in the next section.

The two-stream and CUDA-graph modes only change how the same GPU work is scheduled, and they change no detection:

<!-- table:fidelity_modes -->
| C++ mode, against one stream without a graph | Precision | Reference detections (fused) | Test detections (fused) | Matched | Identical frames | Dump byte-identical |
|---|---|---|---|---|---|---|
| `--streams 2` | FP16 | 6278 | 6278 | 100.00% | 100.00% | yes |
| `--cuda-graph` | FP16 | 6278 | 6278 | 100.00% | 100.00% | yes |
| `--streams 2 --cuda-graph` | FP16 | 6278 | 6278 | 100.00% | 100.00% | yes |
| `--streams 2` | FP32 | 6264 | 6264 | 100.00% | 100.00% | yes |
| `--cuda-graph` | FP32 | 6264 | 6264 | 100.00% | 100.00% | yes |
| `--streams 2 --cuda-graph` | FP32 | 6264 | 6264 | 100.00% | 100.00% | yes |
<!-- /table:fidelity_modes -->

## 5. Accuracy on the test split

All three models were retrained on the public train split (14,122 images), with every choice made on the validation split (3,099 images), and evaluated on the test split (4,306 images) at the end. A box counts as found at IoU 0.5 with the same class; precision, recall and F1 are at confidence 0.25, the pipeline's threshold.

<!-- table:accuracy -->
| Configuration | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Detector A (YOLO26n), 640 px | 0.7435 | 0.6850 | 0.7130 | 3557 | 1227 | 1636 |
| Detector B (YOLOv12n + P2), 416 px | 0.7393 | 0.6582 | 0.6964 | 3418 | 1205 | 1775 |
| **Fused A + B (the pipeline)** | 0.7462 | 0.6884 | 0.7161 | 3575 | 1216 | 1618 |
| Fused, without the smoke filter | 0.7457 | 0.6902 | 0.7169 | 3584 | 1222 | 1609 |
| Detector B, 640 px, alone | 0.7218 | 0.7219 | 0.7219 | 3749 | 1445 | 1444 |
| YOLOv12n baseline, 640 px, alone | 0.7360 | 0.7098 | 0.7227 | 3686 | 1322 | 1507 |
<!-- /table:accuracy -->

The fused output of the C++ program and of Ultralytics' TensorRT FP16 export, scored with the same code:

<!-- table:cpp_test -->
| Fused output on the test split | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Python + PyTorch, FP32 | 0.7462 | 0.6884 | 0.7161 | 3575 | 1216 | 1618 |
| Python + Ultralytics TensorRT, FP16 | 0.7467 | 0.6890 | 0.7167 | 3578 | 1214 | 1615 |
| C++ + TensorRT, FP32 | 0.7470 | 0.6896 | 0.7171 | 3581 | 1213 | 1612 |
| C++ + TensorRT, FP16 | 0.7460 | 0.6884 | 0.7161 | 3575 | 1217 | 1618 |
<!-- /table:cpp_test -->

<details>
<summary>Detector metrics from Ultralytics (mAP) and training</summary>

<!-- table:detectors -->
| Detector (Ultralytics val, test split) | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| detector A, 640 px | 0.754 | 0.665 | 0.742 | 0.420 |
| detector B, 416 px | 0.727 | 0.645 | 0.704 | 0.396 |
| detector B, 640 px | 0.744 | 0.678 | 0.747 | 0.427 |
| YOLOv12n baseline, 640 px | 0.750 | 0.692 | 0.747 | 0.427 |
<!-- /table:detectors -->

<!-- table:training -->
| Model | Epochs | Training time | Best epoch | Val precision | Val recall | Val mAP50 | Val mAP50-95 |
|---|---|---|---|---|---|---|---|
| Detector A, YOLO26n | 20 | 1.00 h | 20 | 0.751 | 0.668 | 0.747 | 0.431 |
| Detector B, YOLOv12n + P2 | 30 | 1.58 h | 30 | 0.749 | 0.680 | 0.748 | 0.437 |
| Baseline, YOLOv12n | 30 | 1.27 h | 30 | 0.759 | 0.679 | 0.748 | 0.437 |
<!-- /table:training -->

![Validation mAP50-95 per epoch](assets/training.png)

</details>

### Which differences are real

Small F1 differences on 4,306 images can be noise. Each comparison below scores two configurations on the same images and resamples those images 2,000 times. Many test images are consecutive frames of one video and nearly duplicate each other, so the intervals resample blocks of 20 consecutive frames. Every claim on this page uses those block intervals; intervals over single images are listed for comparison.

![Paired bootstrap of F1 differences](assets/decisions-f1.png)

<!-- table:bootstrap -->
| Comparison (test minus reference) | Metric | Difference | 95% CI, blocks of 20 frames | 95% CI, single images |
|---|---|---|---|---|
| fused pipeline vs the YOLOv12n baseline alone | F1 | -0.0065 | [-0.0154, +0.0028] | [-0.0164, +0.0032] |
| fused pipeline vs detector A alone | F1 | +0.0031 | [-0.0053, +0.0117] | [-0.0054, +0.0111] |
| fused pipeline vs detector B alone (416 px) | F1 | **+0.0197** | [+0.0103, +0.0293] | [+0.0118, +0.0279] |
| oversized-smoke filter, on vs off | F1 | -0.0007 | [-0.0017, +0.0002] | [-0.0017, +0.0001] |
| P2 head (detector B vs baseline, 640 px) | F1 | -0.0008 | [-0.0094, +0.0075] | [-0.0097, +0.0076] |
| SAHI on the baseline, GREEDYNMM merge | F1 | **-0.0450** | [-0.0565, -0.0352] | [-0.0538, -0.0364] |
| SAHI on the baseline, NMS merge | F1 | **-0.0768** | [-0.0923, -0.0629] | [-0.0862, -0.0678] |
| detector B at 416 px instead of 640 px | F1 | **-0.0254** | [-0.0378, -0.0144] | [-0.0354, -0.0152] |
| C++ TensorRT FP32 vs Python (fused) | F1 | **+0.0010** | [+0.0002, +0.0018] | [+0.0002, +0.0019] |
| TensorRT FP16 vs FP32 (fused) | F1 | -0.0011 | [-0.0026, +0.0004] | [-0.0025, +0.0003] |
| P2 head vs baseline, both 640 px | recall, small objects | +0.0108 | [-0.0166, +0.0358] | [-0.0134, +0.0344] |
| SAHI NMS merge vs the baseline | recall, small objects | +0.0254 | [-0.0027, +0.0521] | [+0.0010, +0.0503] |
| SAHI NMS merge vs the P2 head at 640 px | recall, small objects | +0.0147 | [-0.0175, +0.0461] | [-0.0140, +0.0452] |
| detector B at 416 px instead of 640 px | recall, small objects | **-0.1642** | [-0.1935, -0.1314] | [-0.1956, -0.1341] |
<!-- /table:bootstrap -->

What the intervals say:

1. **The fusion is not better than one plain detector at 640 px.** It is 0.0065 below the YOLOv12n baseline and 0.0031 above detector A, and both intervals include zero. It is clearly better only than detector B at 416 px (+0.020), the weaker of its two inputs.
2. **The port keeps the accuracy.** C++ FP32 scores 0.0010 above Python; the interval [+0.0002, +0.0018] excludes zero, so the difference is real, but it is one thousandth of F1. FP16 against FP32 is -0.0011, inside the noise.
3. **Detector B's 416 px input costs real accuracy.** Against the same model at 640 px: -0.025 F1 and -0.164 small-object recall, both far outside the noise.
4. **The P2 head does not change F1.** Detector B and the baseline at 640 px differ by -0.0008 in F1 and +0.011 in small-object recall, both inside the noise. SAHI is in the next section.

## 6. Small objects: the P2 head against SAHI

Small objects were the reason for detector B's P2 head, which adds a detection scale at stride 4. The common alternative is [SAHI](https://github.com/obss/sahi): cut the frame into overlapping tiles, run the detector on each tile and on the full frame, and merge the boxes. Both were measured on the test split against the same plain YOLOv12n. SAHI was run with its default merge (GREEDYNMM, intersection over the smaller box at 0.5) and with plain NMS at IoU 0.5.

![The P2 head against SAHI](assets/sahi-vs-p2.png)

<!-- table:sahi -->
| Configuration | Precision | Recall | F1 | Recall small (1023 boxes) | Recall medium (1845 boxes) | Recall large (2325 boxes) | ms/image median (1280x720) | p99 |
|---|---|---|---|---|---|---|---|---|
| YOLOv12n baseline, 640 px | 0.736 | 0.710 | 0.723 | 0.484 | 0.701 | 0.816 | 24.50 | 34.01 |
| YOLOv12n baseline + SAHI, 640 px slices, overlap 0.2, GREEDYNMM IOS 0.5 | 0.675 | 0.680 | 0.678 | 0.450 | 0.671 | 0.789 | 173.36 | 265.41 |
| YOLOv12n baseline + SAHI, 640 px slices, overlap 0.2, NMS IOU 0.5 | 0.576 | 0.736 | 0.646 | 0.509 | 0.741 | 0.831 | 177.41 | 219.99 |
| detector B (YOLOv12n + P2), 640 px | 0.722 | 0.722 | 0.722 | 0.495 | 0.719 | 0.825 | 33.26 | 53.32 |
| detector B (YOLOv12n + P2), 416 px | 0.739 | 0.658 | 0.696 | 0.330 | 0.644 | 0.814 | 27.76 | 59.37 |
<!-- /table:sahi -->

How to read it:

1. **SAHI with NMS finds the most small objects.** Its small-object recall is 0.509, against 0.495 for the P2 head at 640 px and 0.484 for the plain baseline. Against the P2 head the gain (+0.015) is inside the noise (section 5).
2. **It pays for them with false boxes.** Precision drops from 0.736 to 0.576 with NMS and to 0.675 with SAHI's default GREEDYNMM, so F1 falls to 0.646 and 0.678, against 0.723. GREEDYNMM merges overlapping boxes into one, which removes the duplicates between tiles; it also ends below the baseline in small-object recall (0.450), which suggests that it merges neighbouring small objects as well. That was not checked box by box.
3. **It costs seven detector passes per frame.** SAHI cuts a 1280x720 frame into six 640 px tiles and runs the detector on each tile and on the full frame. In PyTorch that takes 173 ms (GREEDYNMM) and 177 ms (NMS) per frame, against 24.5 ms for the plain baseline and 33.3 ms for the P2 head at 640 px: 7 and 5 times as long. SAHI was not ported to TensorRT; there it would still run the detector seven times per frame.

**Is the comparison fair to SAHI?** At one shared threshold, a method that adds many low-score boxes looks worse than it is. The boxes kept at conf 0.25 were therefore filtered at every threshold up to 0.80, without new inference. The right panel looks at whole images, as an alarm would: an image raises an alarm when any box passes the threshold.

![F1 by threshold and image-level alarm rates](assets/operating-points.png)

<!-- table:operating_points -->
| Configuration | F1 at conf 0.25 | Best F1 over thresholds | at conf | Image detection rate (2,301 images with fire or smoke) | Image false-alarm rate (2,005 images without) |
|---|---|---|---|---|---|
| YOLOv12n baseline, 640 px | 0.723 | 0.723 | 0.25 | 93.96% | 2.54% |
| baseline + SAHI, GREEDYNMM merge | 0.678 | 0.681 | 0.30 | 95.22% | 10.67% |
| baseline + SAHI, NMS merge | 0.646 | 0.655 | 0.35 | 95.22% | 10.67% |
| detector B (P2 head), 640 px | 0.722 | 0.724 | 0.30 | 93.96% | 2.54% |
| detector B (P2 head), 416 px | 0.696 | 0.696 | 0.25 | 91.79% | 2.19% |
| detector A, 640 px | 0.713 | 0.713 | 0.25 | 91.70% | 1.90% |
| fused pipeline (A + B at 416 px) | 0.716 | 0.720 | 0.30 | 94.61% | 3.49% |
<!-- /table:operating_points -->

How to read it:

1. **A higher threshold does not rescue SAHI.** Its best F1 is 0.681 with GREEDYNMM (conf 0.30) and 0.655 with NMS (conf 0.35). The P2 head at 640 px stays above both at every threshold from 0.25 to 0.80; the plain baseline stays above them up to 0.60, and below GREEDYNMM from 0.65 on, where every configuration's F1 is under 0.53.
2. **SAHI raises four times as many false alarms on empty images.** At conf 0.25, 10.7% of the 2,005 images without fire or smoke get at least one SAHI box, against 2.5% for the baseline and for the P2 head. To come down to 2.8% SAHI needs conf 0.50, and there it raises an alarm on 81.9% of the 2,301 images with fire or smoke, against 94.0% for the baseline at conf 0.25. Both merges give the same image-level rates, because a merge keeps the highest score of the boxes it merges.
3. **The fusion does not help at the image level either.** At conf 0.25 it raises an alarm on 94.6% of the images with fire or smoke and on 3.5% of the empty ones, against 94.0% and 2.5% for the baseline; at conf 0.30 it is at 93.0% and 2.6%.

## 7. Decisions

| # | Decision | Default I did not take | Deciding evidence |
|---|---|---|---|
| 1 | Retrain all three models on the public split | Keep the earlier checkpoints | Their training split was not recorded and their stored metrics did not reproduce on the public validation split, so they could not be compared with anything |
| 2 | Raw one-to-many head plus NMS in C++ for both detectors | YOLO26's end-to-end (NMS-free) export for detector A | One decode and NMS path for both engines, checked against PyTorch on the same candidates (section 4) |
| 3 | Letterbox in a CUDA kernel with OpenCV-exact tap tables | OpenCV on the CPU, or a GPU resize that is only close | Bit-identical input tensors and 1.8 to 2.3 ms saved per frame |
| 4 | `rect=False` in every Python call | Ultralytics' default rectangular letterbox | The engines have fixed square inputs; with `rect=True` the Python reference would see a different input than the C++ program |
| 5 | Ship FP16 | FP32 | 1.65 ms faster per frame with two streams and a CUDA graph (4.07 to 2.42 ms), 0.30% of the fused detections change, and test F1 moves by -0.0011, inside the noise [-0.0026, +0.0004] |
| 6 | Replay all GPU work of a frame from one CUDA graph, with the two detectors on two streams | Launch the kernels one by one on one stream, as TensorRT's `enqueueV3` does | 8.67 to 2.42 ms per frame in FP16 with byte-identical detections; `trtexec` shows the same engines at a third (FP16) to a half (FP32) of their GPU time when replayed from a graph. Two streams without the graph gain nothing (section 8) |
| 7 | Report FP32 as "TF32 allowed" | Force strict FP32 in one framework | Both PyTorch and `trtexec` allow TF32 by default; turning it off on one side only would make the comparison unfair |
| 8 | Small objects through the P2 head | SAHI slicing | SAHI's best F1 over all thresholds is 0.681, against 0.724 for the P2 head at 640 px; it raises an alarm on 10.7% of empty images against 2.5%, and takes 5 times as long per frame (173 to 177 ms against 33 ms). Its small-object recall edge with NMS (+0.015) is inside the noise |
| 9 | Match detections box by box at IoU 0.9 | Compare F1 only | F1 can stay equal while individual boxes move; the box match shows the 0.13% and 0.30% that change |
| 10 | Paired block bootstrap for every accuracy comparison | Compare point estimates | Several differences in section 5 are smaller than their interval |

## 8. What did not work

- **The fusion does not beat one plain detector.** Its test F1 (0.716) is 0.0065 below one plain YOLOv12n at 640 px (0.723) and 0.0031 above detector A alone; neither difference is outside the noise, and the pipeline runs two networks to get there. It is clearly better only than detector B at 416 px. At the image level it raises slightly more false alarms than the baseline (3.5% of empty images against 2.5%).
- **Detector B at 416 px gives up most of its P2 head's advantage.** At 640 px the P2 head has the best small-object recall of the plain detectors (0.495); at the pipeline's 416 px it drops to 0.330, the lowest of all configurations. The 416 px input was a speed choice made before small-object recall was measured.
- **SAHI does not pay off here.** With either merge it lowers F1 by 0.045 to 0.077 against the plain baseline, raises an alarm on four times as many empty images, and takes 7 times as long per frame. Its one gain, small-object recall with NMS (+0.025 over the baseline, +0.015 over the P2 head), is inside the noise of the block bootstrap.
- **The oversized-smoke filter does nothing measurable.** Turning it off moves F1 from 0.7161 to 0.7169. With the filter, the test split has 9 fewer correct and 6 fewer wrong boxes; the difference, -0.0007, has a block interval of [-0.0017, +0.0002].
- **Two CUDA streams alone gain nothing.** Running the two detectors on two streams without a graph moves the median by -0.11 ms in FP32 (10.15 to 10.04 ms) and by +0.11 ms in FP16 (8.67 to 8.78 ms). Without a graph the host thread launches the kernels of both engines in turn, and under WDDM the launches, not the GPU, probably set the pace, so a second stream has little to overlap; this was not profiled. Inside one CUDA graph the same two streams save 0.43 ms in FP16 (2.85 to 2.42 ms) and 0.60 ms in FP32 (4.67 to 4.07 ms).
- **On one stream, the C++ engines were slower than Ultralytics'.** Before the CUDA graph, the two engines took 8.05 ms per frame in the C++ program against 4.60 ms in Ultralytics' TensorRT pipeline (FP16), which replays each engine from a CUDA graph. The first version of the port was faster than Ultralytics' TensorRT export (8.67 against 12.46 ms) only because of the work around the engines.
- **INT8 was not measured.** The calibration script ([`scripts/calibrate_int8.py`](scripts/calibrate_int8.py)) and the engine build option exist, but no INT8 engine was built or evaluated, so nothing on this page is about INT8.

## 9. Test setup

| | |
|---|---|
| Machine | Acer Nitro AN517-42 laptop, on AC power, Windows power plan "Balanced" |
| GPU | NVIDIA GeForce RTX 3070 Ti Laptop GPU, 8 GB, driver 621.47, WDDM driver model |
| CPU, RAM | AMD Ryzen 7 6800H, 31.2 GB |
| OS | Windows 11 Home 10.0.26300 |
| C++ | CUDA 12.9.1, TensorRT 10.16.1.11, MSVC 14.44 (VS 2022 Build Tools 17.14), CMake 4.4.0, Ninja, OpenCV 4.12.0 from vcpkg |
| Python | 3.12.6, PyTorch 2.11.0+cu128, Ultralytics 8.4.249, TensorRT 10.16.1.11 (Python wheel), ONNX 1.24.0, ONNX Runtime GPU 1.32.0, SAHI 0.15.0 |
| Ultralytics TensorRT engines | `scripts/export_ultralytics_trt.py`: FP32 and FP16, batch 1, static input, raw one-to-many head (`end2end: False`), the same input and output shapes as this port's engines (`results/ultralytics_trt_export.json`) |
| Video | fire03.mp4, 1280x720, 29.97 fps, 3,268 frames; 50 warm-up frames, 3,218 measured. Not in the repository |
| Data | Test split, 4,306 images; the validation split for every choice |

Every latency number on this page comes from one session of 13 timing runs, one after another with no other GPU work, on 2026-12-20. The GPU temperature (52 to 75 °C), clocks and power before each run are in [`results/bench_session_gpu_state.json`](results/bench_session_gpu_state.json). A control run of the C++ FP16 configuration shortly before that session took 8.81 ms per frame ([`results/bench_cpp_fp16_gpu_control.json`](results/bench_cpp_fp16_gpu_control.json)) against 8.67 ms in the session, with identical detections: medians move by a few percent between sessions on this laptop, so configurations are compared only within one session. Windows' WDDM driver model adds launch and synchronisation overhead that a Linux machine would not have, so the absolute numbers are specific to this setup. The values are also in [`results/test_setup.json`](results/test_setup.json).

## 10. Build and run

Tested on Windows 11 only. Needs an NVIDIA GPU, CUDA 12.x, TensorRT 10.x, OpenCV 4 with `videoio` and `highgui`, CMake 3.24 or newer, and Python 3.10 or newer for the export scripts.

```bash
# 1. Python side: weights, ONNX export, engines
pip install -r requirements.txt
# put the weights from the v0.2.0 release into models/
python scripts/export_onnx.py --images <dataset>/data/test/images
python scripts/build_engines.py --trtexec <TensorRT>/bin/trtexec --precisions fp32 fp16

# 2. C++ side
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTENSORRT_ROOT=<TensorRT> \
      -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
cmake --build cpp/build
ctest --test-dir cpp/build        # fusion golden cases and the letterbox check

# 3. Run
cpp/build/fire_trt --source video.mp4 --engine-a models/detector_a_640_fp16.engine \
    --engine-b models/detector_b_416_fp16.engine --precision fp16 --streams 2 --cuda-graph --show
```

`--streams 2` runs the two detectors on two CUDA streams and `--cuda-graph` replays all GPU work of a frame from one CUDA graph, captured again when the frame size or a buffer changes; both need the default `--preprocess gpu`, and together they give the fastest numbers on this page. `--show` plays the video in a window at its own frame rate (q quits); `--out annotated.mp4` writes it to a file instead; `--overlay-text` replaces the latency caption in the corner (the GIF above uses `--overlay-text "C++ TensorRT FP16"`); `--json` and `--dump` write the latency and the detections used throughout this page. With OpenCV from vcpkg on Windows, MP4 files are read through OpenCV's FFmpeg plugin DLL. CMake copies it next to the program when `-DOPENCV_FFMPEG_PLUGIN=<path to opencv_videoio_ffmpeg*.dll>` is given; the DLL ships with `opencv-python`.

The Python pipeline runs on its own as well: `python main.py --source video.mp4`.

**Weights and ONNX files** are not tracked in git. They are attached to the [v0.2.0 release](https://github.com/Ilker-Findik/FireDetection/releases/tag/v0.2.0).

## 11. Reproducing every number

The tables on this page are rebuilt from `results/` by `python scripts/make_tables.py`, and the figures by `python scripts/make_figures.py`. `make_tables.py --check` fails when the page and the files disagree.

| Result | Command | Output |
|---|---|---|
| Training | `python scripts/train.py --data-root <dataset> --weights-dir <dir with yolo26n.pt and yolo12n.pt>`, then `scripts/collect_training.py` | `results/train/` |
| Test accuracy, Python | `python evaluate.py --data-root <dataset> --dump test_python.jsonl` | `results/eval_test.json` |
| ONNX and its check | `python scripts/export_onnx.py --images <dataset>/data/test/images` | `results/onnx_check.json` |
| Engines | `python scripts/build_engines.py --trtexec <trtexec>` | `results/trtexec.json` |
| Ultralytics TensorRT engines | `python scripts/export_ultralytics_trt.py` | `results/ultralytics_trt_export.json` |
| Engines with and without a CUDA graph | `python scripts/trtexec_cuda_graph.py --trtexec <trtexec> --precisions fp16 fp32` | `results/trtexec_cuda_graph.json` |
| Letterbox check | `test_preprocess --dump <dir> <images>`, then `python scripts/check_preprocess.py` | `results/preprocess_check.json` |
| Latency, Python | `python scripts/bench_python.py --source fire03.mp4 --json ... --dump ...` | `results/bench_python.json` |
| Latency, Python with Ultralytics TensorRT | `python scripts/bench_python.py --source fire03.mp4 --model-a models/detector_a_ultra_fp16.engine --model-b models/detector_b_ultra_fp16.engine --pipeline python_ultralytics_trt --precision fp16 --json ...`, and the same for fp32 | `results/bench_python_trt_*.json` |
| Latency, C++ | `fire_trt --source fire03.mp4 --precision fp16 --preprocess gpu --json ... --dump ...`, the same for fp32 and cpu, and with `--streams 2`, `--cuda-graph` or both | `results/bench_cpp_*.json` |
| Fidelity | `python scripts/compare_detections.py <reference.jsonl> <test.jsonl> --json ...` | `results/fidelity_video_*.json` |
| Test accuracy, Ultralytics TensorRT | `python evaluate.py --data-root <dataset> --model-a models/detector_a_ultra_fp16.engine --model-b models/detector_b_ultra_fp16.engine --pipeline-only --skip-detectors --precision FP16 --out results/eval_test_python_trt_fp16.json` | `results/eval_test_python_trt_fp16.json` |
| Test accuracy, C++ | `fire_trt --source <dataset>/data/test/images --dump ...`, then `python scripts/eval_dump.py` | `results/eval_test_cpp_*.json` |
| SAHI and the P2 head | `python scripts/eval_sahi.py --data-root <dataset> --dump-dir <dir> --json results/sahi_vs_p2.json`, then the NMS merge with `--configs baseline_sahi --postprocess NMS --match-metric IOU --sahi-key baseline_sahi_nms_iou` added | `results/sahi_vs_p2.json` |
| Bootstrap | `python scripts/bootstrap_f1.py --data-root <dataset> --python ... --cpp-fp32 ... --cpp-fp16 ... --sahi-dir ... --json results/bootstrap_f1.json` | `results/bootstrap_f1.json` |
| Threshold sweep | `python scripts/operating_points.py --data-root <dataset> --python ... --sahi-dir ... --json results/operating_points.json` | `results/operating_points.json` |

## 12. What is not claimed

| Not claimed | Why |
|---|---|
| That the fusion improves accuracy | It does not on this test split (section 8) |
| That the pipeline is this fast on other GPUs | One laptop GPU under Windows was measured, and engines are built per GPU and TensorRT version |
| That the CUDA graph helps as much on Linux | WDDM makes kernel launches expensive; on Linux the gap between launching kernels one by one and replaying a graph is probably smaller. Not measured |
| Real-world fire detection performance | One public dataset with its own labelling; no field data and no false-alarm rate over time on a real camera |
| That FP16 never changes a detection | It changes 0.30% of them on the video |
| Anything about INT8 | Not built, not measured |
| Comparability with published D-Fire results | The Kaggle re-split differs from the original D-Fire split |

## 13. Lessons

1. **How the engines are launched matters as much as the engines.** TensorRT took the two networks from 42.5 ms in PyTorch to 4.6 ms in Ultralytics' own export (FP16), and C++ took the work around them from about 7.4 ms to 0.5 ms. But on one stream the C++ engines were slower than Ultralytics' graph-replayed ones, and the largest step after TensorRT itself was the CUDA graph: 8.67 to 2.85 ms per frame. FP16 gained 1.5 ms before the graph and made the frame 1.7 times faster after it.
2. **Close-enough preprocessing is not enough.** A bit-exact letterbox made every later comparison clean: when the C++ output differs from Python, the reason has to be inside the engines.
3. **Measure the design, not only the port.** The fusion and the 416 px input were design intents. Measured, neither helped.
4. **Give the alternative its best setting before ruling it out.** SAHI was run with its default merge and with plain NMS, and filtered at every threshold, before it was ruled out. The NMS run changed one finding: with it, SAHI has the highest small-object recall of all configurations (inside the noise against the P2 head), which the default merge alone would have hidden. It did not change the decision.
5. **Compare against the strongest easy baseline.** Against PyTorch, the first C++ version looked 5.8 times faster. Against Ultralytics' own TensorRT export it was 1.44 times faster, and its engine stage was slower. That comparison is what led to the CUDA graph.

## 14. What comes next

- Run detector B at 640 px alone, without detector A and the fusion, and measure it against the current pipeline on latency and small-object recall.
- Build and evaluate INT8 engines with the existing calibration script.
- Overlap consecutive frames (upload and letterbox of the next frame while the engines run on the current one) and measure throughput, not only latency.
- Measure on Linux, with and without the CUDA graph, to separate the WDDM launch overhead from the pipeline itself.
- Train longer: all three models were still improving at their last epoch.

## Stack

| Area | Tools |
|---|---|
| Training and reference pipeline | Python 3.12, PyTorch 2.11, Ultralytics 8.4 |
| Export and checks | ONNX, ONNX Runtime, onnxslim |
| Inference | C++17, CUDA 12.9 (a letterbox kernel, streams, CUDA graphs), TensorRT 10.16, OpenCV 4.12 |
| Build and tests | CMake, Ninja, vcpkg, CTest, GitHub Actions |
| Evaluation | NumPy, SAHI 0.15, matplotlib |

## Data and credits

The detectors are trained on [Smoke-Fire-Detection-YOLO](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo) (Kaggle, CC0-1.0), a re-split of the D-Fire dataset: Venâncio, Lisboa and Barbosa, *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices*, Neural Computing and Applications, 2022, [doi:10.1007/s00521-022-07467-z](https://doi.org/10.1007/s00521-022-07467-z). The splits have 14,122 training, 3,099 validation and 4,306 test images; class 0 is `smoke`, class 1 is `fire`.

YOLO26 and YOLOv12 come from [Ultralytics](https://github.com/ultralytics/ultralytics). SAHI is by Akyon et al., [github.com/obss/sahi](https://github.com/obss/sahi).

## License

The code in this repository is MIT licensed, see [LICENSE](LICENSE). It depends on Ultralytics, which is licensed under AGPL-3.0, and the weights are trained with it: check those terms before reusing the weights or the Python pipeline.

---

**İlker Fındık**, Computer Engineering, Erciyes University. Computer vision and machine learning.

[LinkedIn](https://www.linkedin.com/in/ilkerfindik/) · [GitHub](https://github.com/Ilker-Findik) · [Kaggle](https://kaggle.com/ilkerfindik)
