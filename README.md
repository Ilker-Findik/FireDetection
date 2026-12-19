# Fire and smoke detection on TensorRT

![The C++ TensorRT FP16 pipeline on a wildfire video](assets/demo.gif)

<sub>fire03.mp4 annotated by the C++ TensorRT FP16 pipeline. Red: fire, blue: smoke. The time in the corner comes from the run that also drew and encoded this video; the benchmark runs below measure the pipeline without drawing or encoding.</sub>

**A two-detector YOLO pipeline for fire and smoke, ported from Python to a C++ TensorRT program with a CUDA preprocessing kernel. On a laptop RTX 3070 Ti it runs in 8.2 ms per frame instead of 48.7 ms, and FP16 changes 0.30% of its final detections. Every number on this page was measured on that machine and is generated from the files in [`results/`](results).**

[Main result](#3-main-result-59x-faster-at-the-same-accuracy) · [Keeping the port faithful](#4-keeping-the-port-faithful) · [What did not work](#8-what-did-not-work) · [Build and run](#10-build-and-run) · [Reproduce](#11-reproducing-every-number)

> [!NOTE]
> This is an engineering port and a measurement study, not a new detector. The detectors are two small YOLO models retrained on the public split of a public dataset. The work is the C++ / TensorRT / CUDA inference path, the checks that it reproduces the Python pipeline, and a measured account of which design choices helped and which did not.

## At a glance

| | |
|---|---|
| **Task** | Boxes for `smoke` and `fire` in video frames |
| **Pipeline** | Detector A (YOLO26n, 640 px) and detector B (YOLOv12n with an extra P2 head, 416 px) on every frame, then a four-step hand-written fusion |
| **Port** | C++17 host program, TensorRT 10.16 engines (FP32 and FP16), a CUDA letterbox kernel, the fusion ported to C++ |
| **Latency** | 48.74 ms (Python, PyTorch) to 9.62 ms (C++, TensorRT FP32) and 8.21 ms (FP16), median per frame: 5.9x |
| **Fidelity** | C++ FP32 against Python: 0.13% of the fused detections change. FP16 against FP32: 0.30% |
| **Preprocessing** | The CUDA letterbox is bit-identical to Ultralytics on 100 of 100 test images at both input sizes, and saves 1.8 to 2.4 ms per frame |
| **Accuracy** | Test F1 of the fused output: 0.716 in Python, 0.717 in C++ FP32, 0.716 in C++ FP16 |
| **Negative results** | The fusion of two detectors does not beat one plain YOLOv12n at 640 px (F1 0.716 against 0.723, inside the noise). SAHI slicing lowers F1 to 0.678 or 0.646, depending on the merge, and takes 7 times as long per frame. See [What did not work](#8-what-did-not-work) |
| **Hardware** | Laptop RTX 3070 Ti 8 GB, Ryzen 7 6800H, Windows 11, GPU driver in WDDM mode |

## Contents

1. [The problem and the constraints](#1-the-problem-and-the-constraints)
2. [How the pipeline works](#2-how-the-pipeline-works)
3. [Main result: 5.9x faster at the same accuracy](#3-main-result-59x-faster-at-the-same-accuracy)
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

A fire camera has to raise an alarm on the first frames that show flames or smoke, often small and far away, and it has to keep up with the video. The Python version of this pipeline runs two detectors and a fusion step per frame through Ultralytics and PyTorch. At 48.7 ms per frame it cannot keep up with 30 fps video on this GPU, and it cannot be shipped as one native program.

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

## 3. Main result: 5.9x faster at the same accuracy

![Per-frame latency, Python against C++ TensorRT](assets/latency.png)

How to read it:

1. **The two networks are most of the frame.** In Python, detector B takes 24.4 ms and detector A 17.0 ms per frame. The TensorRT engines run them in 5.3 and 3.7 ms (FP32). That accounts for 32 of the 39 ms saved.
2. **The work around the networks nearly disappears.** Ultralytics' preprocessing, postprocessing and call overhead add up to about 7.3 ms per frame. In C++ the same work (upload, letterbox, outputs to host, NMS, fusion) takes about 0.5 ms.
3. **FP16 adds less than expected.** FP16 saves 1.4 ms over FP32 (9.62 to 8.21 ms). FP32 here allows TF32 for convolutions, the default of both PyTorch and `trtexec`, so the FP32 engines already use the tensor cores; and at batch 1 these small networks are probably limited by kernel launches and memory traffic more than by arithmetic. That second reason was not profiled.
4. **The tail improves more than the median.** p99 drops from 58.1 ms to 10.7 ms.

End-to-end latency, median and p99 over 3,218 frames after 50 warm-up frames:

<!-- table:latency -->
| Pipeline | Preprocessing | Median (ms) | p99 (ms) | Speed-up (median) |
|---|---|---|---|---|
| Python + PyTorch, FP32 | Ultralytics (CPU) | 48.74 | 58.10 | 1.00x |
| C++ + TensorRT, FP32 | CUDA kernel | 9.62 | 13.95 | 5.07x |
| C++ + TensorRT, FP16 | CUDA kernel | 8.21 | 10.74 | 5.93x |
| C++ + TensorRT, FP32 | OpenCV (CPU) | 11.46 | 15.87 | 4.25x |
| C++ + TensorRT, FP16 | OpenCV (CPU) | 10.58 | 16.02 | 4.61x |
<!-- /table:latency -->

"End to end" is a frame in host memory to fused detections in host memory, excluding video decoding, drawing and encoding. Python is timed with `time.perf_counter` around synchronised CUDA work, and its breakdown comes from Ultralytics' own per-stage timers; the C++ GPU stages are timed with CUDA events on one stream.

<details>
<summary>Stage by stage: C++ (FP32 and FP16), Python, and the engines alone</summary>

<!-- table:cpp_stages -->
| Stage | FP32 median | FP32 p99 | FP16 median | FP16 p99 |
|---|---|---|---|---|
| Frame upload (pinned host to device) | 0.23 | 0.24 | 0.23 | 0.24 |
| Letterbox, both sizes (CUDA) | 0.080 | 0.19 | 0.082 | 0.18 |
| Detector A, 640 px | 3.72 | 5.29 | 3.04 | 4.29 |
| Detector B, 416 px | 5.34 | 8.07 | 4.62 | 6.14 |
| Outputs to host | 0.085 | 0.12 | 0.081 | 0.13 |
| Decode and NMS, both models (CPU) | 0.093 | 0.15 | 0.090 | 0.12 |
| Fusion (CPU) | 0.004 | 0.010 | 0.004 | 0.008 |
| **End to end** | 9.62 | 13.95 | 8.21 | 10.74 |
| Video decode (not in end to end) | 1.15 | 1.40 | 1.14 | 1.43 |
<!-- /table:cpp_stages -->

<!-- table:python_stages -->
| Stage (Python) | Median (ms) | Mean (ms) |
|---|---|---|
| Detector A preprocess | 1.34 | 1.41 |
| Detector A inference | 16.96 | 17.16 |
| Detector A postprocess | 1.57 | 1.60 |
| Detector B preprocess | 0.89 | 0.91 |
| Detector B inference | 24.40 | 24.62 |
| Detector B postprocess | 1.68 | 1.71 |
| Rest of the two predict calls | 1.51 | 1.51 |
| Fusion | 0.28 | 0.29 |
| **End to end** | 48.74 | 49.21 |
<!-- /table:python_stages -->

GPU compute time of each engine alone, from `trtexec` (no host work, no copies):

<!-- table:trtexec -->
| Engine | Precision | GPU compute median (ms) | p99 (ms) | Size |
|---|---|---|---|---|
| detector_a_640_fp32 | FP32 | 3.58 | 4.44 | 11.5 MB |
| detector_a_640_fp16 | FP16 | 2.78 | 3.71 | 8.3 MB |
| detector_b_416_fp32 | FP32 | 5.08 | 6.58 | 13.6 MB |
| detector_b_416_fp16 | FP16 | 4.37 | 6.31 | 9.4 MB |
<!-- /table:trtexec -->

</details>

### The CUDA preprocessing kernel

![CPU letterbox against the CUDA kernel](assets/preprocessing.png)

The CPU path letterboxes each frame twice with OpenCV, converts both results to float tensors and uploads 7 MB per frame. The GPU path uploads the 2.8 MB 8-bit frame once, and one kernel launch per detector writes its letterboxed float input. The resize uses precomputed bilinear tap tables that reproduce OpenCV's `INTER_LINEAR` arithmetic, which is what makes the result bit-identical (next section).

<!-- table:preprocessing -->
| Run | Path | Preprocess median (ms) | Upload median (ms) | Sum (ms) | End to end median (ms) |
|---|---|---|---|---|---|
| FP32 run | OpenCV (CPU), then upload of both float tensors | 1.38 | 0.56 | 1.95 | 11.46 |
| FP32 run | Upload of the frame, then the CUDA kernel | 0.080 | 0.23 | 0.31 | 9.62 |
| FP16 run | OpenCV (CPU), then upload of both float tensors | 1.80 | 0.57 | 2.37 | 10.58 |
| FP16 run | Upload of the frame, then the CUDA kernel | 0.082 | 0.23 | 0.32 | 8.21 |
<!-- /table:preprocessing -->

The CPU letterbox is slower during the FP16 runs (1.80 ms) than during the FP32 runs (1.38 ms), and stayed so when the run order was reversed. The likely cause is the laptop's shared CPU and GPU power budget; it was not investigated further, and both values are reported as measured.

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
<!-- /table:fidelity -->

The C++ FP32 pipeline is not bit-identical to Python: TensorRT picks different convolution kernels than PyTorch, and a score next to the 0.25 threshold can flip. Whether that matters for accuracy is measured, not assumed, in the next section.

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

The fused output of the C++ program, scored with the same code:

<!-- table:cpp_test -->
| Fused output on the test split | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Python + PyTorch, FP32 | 0.7462 | 0.6884 | 0.7161 | 3575 | 1216 | 1618 |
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
| 3 | Letterbox in a CUDA kernel with OpenCV-exact tap tables | OpenCV on the CPU, or a GPU resize that is only close | Bit-identical input tensors and 1.8 to 2.4 ms saved per frame |
| 4 | `rect=False` in every Python call | Ultralytics' default rectangular letterbox | The engines have fixed square inputs; with `rect=True` the Python reference would see a different input than the C++ program |
| 5 | Ship FP16 | FP32 | 1.4 ms faster per frame, 0.30% of the fused detections change, and test F1 moves by -0.0011, inside the noise [-0.0026, +0.0004] |
| 6 | Report FP32 as "TF32 allowed" | Force strict FP32 in one framework | Both PyTorch and `trtexec` allow TF32 by default; turning it off on one side only would make the comparison unfair |
| 7 | Small objects through the P2 head | SAHI slicing | SAHI's best F1 over all thresholds is 0.681, against 0.724 for the P2 head at 640 px; it raises an alarm on 10.7% of empty images against 2.5%, and takes 5 times as long per frame (173 to 177 ms against 33 ms). Its small-object recall edge with NMS (+0.015) is inside the noise |
| 8 | Match detections box by box at IoU 0.9 | Compare F1 only | F1 can stay equal while individual boxes move; the box match shows the 0.13% and 0.30% that change |
| 9 | Paired block bootstrap for every accuracy comparison | Compare point estimates | Several differences in section 5 are smaller than their interval |

## 8. What did not work

- **The fusion does not beat one plain detector.** Its test F1 (0.716) is 0.0065 below one plain YOLOv12n at 640 px (0.723) and 0.0031 above detector A alone; neither difference is outside the noise, and the pipeline runs two networks to get there. It is clearly better only than detector B at 416 px. At the image level it raises slightly more false alarms than the baseline (3.5% of empty images against 2.5%).
- **Detector B at 416 px gives up most of its P2 head's advantage.** At 640 px the P2 head has the best small-object recall of the plain detectors (0.495); at the pipeline's 416 px it drops to 0.330, the lowest of all configurations. The 416 px input was a speed choice made before small-object recall was measured.
- **SAHI does not pay off here.** With either merge it lowers F1 by 0.045 to 0.077 against the plain baseline, raises an alarm on four times as many empty images, and takes 7 times as long per frame. Its one gain, small-object recall with NMS (+0.025 over the baseline, +0.015 over the P2 head), is inside the noise of the block bootstrap.
- **The oversized-smoke filter does nothing measurable.** Turning it off moves F1 from 0.7161 to 0.7169. With the filter, the test split has 9 fewer correct and 6 fewer wrong boxes; the difference, -0.0007, has a block interval of [-0.0017, +0.0002].
- **FP16 is a small win.** 1.4 ms per frame on 9.6 ms. The 5.9x comes from TensorRT and C++, not from lower precision.
- **INT8 was not measured.** The calibration script ([`scripts/calibrate_int8.py`](scripts/calibrate_int8.py)) and the engine build option exist, but no INT8 engine was built or evaluated, so nothing on this page is about INT8.

## 9. Test setup

| | |
|---|---|
| Machine | Acer Nitro AN517-42 laptop, on AC power, Windows power plan "Balanced" |
| GPU | NVIDIA GeForce RTX 3070 Ti Laptop GPU, 8 GB, driver 621.47, WDDM driver model |
| CPU, RAM | AMD Ryzen 7 6800H, 31.2 GB |
| OS | Windows 11 Home 10.0.26300 |
| C++ | CUDA 12.9.1, TensorRT 10.16.1.11, MSVC 14.44 (VS 2022 Build Tools 17.14), CMake 4.4.0, Ninja, OpenCV 4.12.0 from vcpkg |
| Python | 3.12.6, PyTorch 2.11.0+cu128, Ultralytics 8.4.249, ONNX 1.24.0, ONNX Runtime GPU 1.32.0, SAHI 0.15.0 |
| Video | fire03.mp4, 1280x720, 29.97 fps, 3,268 frames; 50 warm-up frames, 3,218 measured. Not in the repository |
| Data | Test split, 4,306 images; the validation split for every choice |

Timing runs ran one at a time with no other GPU work, and the GPU temperature and clocks before each run were logged. Windows' WDDM driver model adds launch and synchronisation overhead that a Linux machine would not have, so the absolute numbers are specific to this setup. The values are also in [`results/test_setup.json`](results/test_setup.json).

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
    --engine-b models/detector_b_416_fp16.engine --precision fp16 --show
```

`--show` plays the video in a window at its own frame rate (q quits); `--out annotated.mp4` writes it to a file instead; `--json` and `--dump` write the latency and the detections used throughout this page. With OpenCV from vcpkg on Windows, MP4 files are read through OpenCV's FFmpeg plugin DLL. CMake copies it next to the program when `-DOPENCV_FFMPEG_PLUGIN=<path to opencv_videoio_ffmpeg*.dll>` is given; the DLL ships with `opencv-python`.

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
| Letterbox check | `test_preprocess --dump <dir> <images>`, then `python scripts/check_preprocess.py` | `results/preprocess_check.json` |
| Latency, Python | `python scripts/bench_python.py --source fire03.mp4 --json ... --dump ...` | `results/bench_python.json` |
| Latency, C++ | `fire_trt --source fire03.mp4 --precision fp16 --preprocess gpu --json ... --dump ...`, and the same for fp32 and cpu | `results/bench_cpp_*.json` |
| Fidelity | `python scripts/compare_detections.py <reference.jsonl> <test.jsonl> --json ...` | `results/fidelity_video_*.json` |
| Test accuracy, C++ | `fire_trt --source <dataset>/data/test/images --dump ...`, then `python scripts/eval_dump.py` | `results/eval_test_cpp_*.json` |
| SAHI and the P2 head | `python scripts/eval_sahi.py --data-root <dataset> --dump-dir <dir> --json results/sahi_vs_p2.json`, then the NMS merge with `--configs baseline_sahi --postprocess NMS --match-metric IOU --sahi-key baseline_sahi_nms_iou` added | `results/sahi_vs_p2.json` |
| Bootstrap | `python scripts/bootstrap_f1.py --data-root <dataset> --python ... --cpp-fp32 ... --cpp-fp16 ... --sahi-dir ... --json results/bootstrap_f1.json` | `results/bootstrap_f1.json` |
| Threshold sweep | `python scripts/operating_points.py --data-root <dataset> --python ... --sahi-dir ... --json results/operating_points.json` | `results/operating_points.json` |

## 12. What is not claimed

| Not claimed | Why |
|---|---|
| That the fusion improves accuracy | It does not on this test split (section 8) |
| That the pipeline is this fast on other GPUs | One laptop GPU under Windows was measured, and engines are built per GPU and TensorRT version |
| Real-world fire detection performance | One public dataset with its own labelling; no field data and no false-alarm rate over time on a real camera |
| That FP16 never changes a detection | It changes 0.30% of them on the video |
| Anything about INT8 | Not built, not measured |
| Comparability with published D-Fire results | The Kaggle re-split differs from the original D-Fire split |

## 13. Lessons

1. **The engine matters more than the precision.** TensorRT took the two networks from 41.4 ms to 9.1 ms in FP32, and C++ took the work around them from 7.3 ms to 0.5 ms. FP16 then added 1.4 ms.
2. **Close-enough preprocessing is not enough.** A bit-exact letterbox made every later comparison clean: when the C++ output differs from Python, the reason has to be inside the engines.
3. **Measure the design, not only the port.** The fusion and the 416 px input were design intents. Measured, neither helped.
4. **Give the alternative its best setting before ruling it out.** SAHI was run with its default merge and with plain NMS, and filtered at every threshold, before it was ruled out. The NMS run changed one finding: with it, SAHI has the highest small-object recall of all configurations (inside the noise against the P2 head), which the default merge alone would have hidden. It did not change the decision.

## 14. What comes next

- Run detector B at 640 px alone, without detector A and the fusion, and measure it against the current pipeline on latency and small-object recall.
- Build and evaluate INT8 engines with the existing calibration script.
- Write both letterboxes in one kernel launch, move NMS and the fusion onto the GPU, and measure whether the launch overhead drops.
- Measure on Linux to separate the WDDM overhead from the pipeline itself.
- Train longer: all three models were still improving at their last epoch.

## Stack

| Area | Tools |
|---|---|
| Training and reference pipeline | Python 3.12, PyTorch 2.11, Ultralytics 8.4 |
| Export and checks | ONNX, ONNX Runtime, onnxslim |
| Inference | C++17, CUDA 12.9, TensorRT 10.16, OpenCV 4.12 |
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
