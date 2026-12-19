# Fire and Smoke Detection

Fire and smoke detection on video. Two YOLO detectors look at every frame at different input sizes, and a hand-written fusion stage merges their boxes into one consistent set.

The pipeline has two deployment targets. The first one, Core ML on Apple hardware, works today. The second one, a C++ program running TensorRT engines on an NVIDIA GPU, is in progress.

> **Status.** The Python pipeline and its Core ML export work. The C++ / TensorRT / CUDA port is in progress, and its results table stays empty until it is measured.

## Pipeline

Each frame goes through three stages: two detectors, a fusion step that merges their output, and drawing.

### Detectors

Both detectors predict the same two classes, `smoke` and `fire`. They differ in architecture and in the input size they run at.

| | Detector A | Detector B |
|---|---|---|
| Architecture | YOLO26n | YOLOv12n with an added P2 detection head |
| Detection scales | P3 to P5 (strides 8 to 32) | P2 to P5 (strides 4 to 32) |
| Input size at inference | 640 px | 416 px |
| Weights | `yolo26v2` | `p2yolo12` |

The two input sizes are meant to split the work by object scale: detector A for small flames, detector B for large ones. This split is a design intent. It has not been measured separately (see [Limitations](#limitations)).

### Fusion

Pooling the boxes of two detectors leaves errors that plain non-maximum suppression (NMS) does not remove. The fusion stage, `fuse_detections` in `main.py`, removes them in four steps.

1. **Class-wise NMS.** Boxes from both detectors are pooled per class, and NMS runs at IoU 0.45.
2. **Containment suppression.** A small box nested inside a larger one can have a low IoU and survive NMS. Two boxes of the same class count as nested when their intersection covers at least 75% of the smaller box. If one box scores more than 0.03 higher, it wins. Within that margin, the tie is broken by source detector and box size (`containment_suppression`).
3. **Oversized smoke filter.** A smoke box that covers more than 80% of the frame with a confidence below 0.70 is dropped.
4. **Fire/smoke conflict.** When a fire box and a smoke box overlap with an IoU of at least 0.6, only the more confident one is kept. On an exact tie, detector A's box is kept.

### Core ML export

Both detectors are exported to Core ML (`.mlpackage`). `main.py` loads the exported packages, so inference runs through Core ML on Apple hardware.

### Segmentation experiment

`unet/main.py` runs a Keras U-Net on webcam frames and overlays the predicted fire mask. It uses a threshold of 0.5 and ignores contours smaller than 500 px². It is a standalone experiment and is not connected to the detection pipeline. Its weights (`unet.h5`) and training code are not in this repository.

## Dataset

The detectors were trained with [Smoke-Fire-Detection-YOLO](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo) (Kaggle, CC0-1.0). It is a re-split version of the D-Fire dataset (Venâncio, Lisboa and Barbosa, *Neural Computing and Applications*, 2022, [doi:10.1007/s00521-022-07467-z](https://doi.org/10.1007/s00521-022-07467-z)).

| Split | Images |
|---|---|
| Train | 14,122 |
| Validation | 3,099 |
| Test | 4,306 |

Class 0 is `smoke` and class 1 is `fire`. Of the 21,527 images, 9,838 contain neither class, which gives the detectors negative examples. The split used during training was not recorded, and it does not match the published one (see [Results](#results)).

## Results

So far, the numbers come from two sources: the validation metrics Ultralytics stored in each checkpoint, and one re-evaluation on the public split. They describe each detector on its own. The fused pipeline has not been evaluated yet.

### Metrics stored in the checkpoints

All three models were trained at 640 px. The table shows the validation metrics saved at the end of each training run, on the split that run used. The third row is a plain YOLOv12n that the pipeline does not use. It is listed as the baseline for the P2 head.

| Model | Role | Epochs | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| YOLO26n | detector A | 20 | 0.719 | 0.636 | 0.712 | 0.407 |
| YOLOv12n + P2 head | detector B | 30 | 0.692 | 0.618 | 0.666 | 0.362 |
| YOLOv12n | baseline, unused | 30 | 0.754 | 0.666 | 0.748 | 0.437 |

On this validation split, the P2 head does not improve the detector: the plain YOLOv12n scores higher on every metric. The P2 head is newly initialised and was trained for only 30 epochs. Whether longer training closes the gap, and whether the head helps on small flames specifically, has not been measured.

### A check against the public split

The stored numbers were checked before being reported. Detector A, re-evaluated with Ultralytics on the public validation split (3,099 images, 3,932 boxes), scores precision 0.618, recall 0.564, mAP50 0.609 and mAP50-95 0.319, well below the stored 0.712 and 0.407.

So the training run did not use the split as it is published, and the stored numbers cannot be compared with other work on this dataset. Retraining on the public train split and reporting on its test split is the next step (see [Roadmap](#roadmap)).

### Pipeline latency

End-to-end latency has not been measured for this version of the pipeline. The first measurement will come from the C++ / TensorRT work below, against the Python / PyTorch pipeline on the same GPU.

## Roadmap

Two pieces of work are next: retraining both detectors on the public split, so that every reported number can be reproduced, and the C++ / TensorRT / CUDA port below.

## C++ / TensorRT / CUDA port (in progress)

The second deployment target runs the same pipeline on an NVIDIA GPU. It uses TensorRT for inference, a C++ host program and a CUDA kernel for preprocessing.

The port has three parts:

1. **Engines.** Both detectors are exported to ONNX at fixed input sizes (640 and 416 px) and built into TensorRT FP16 engines.
2. **CUDA preprocessing.** A kernel does the letterbox resize, BGR to RGB conversion, HWC to CHW layout change and scaling to [0, 1]. The letterbox matches Ultralytics exactly (padding value 114), because any difference would change the detections.
3. **C++ fusion.** The four fusion steps above are ported to C++.

Three measurements are planned. Latency is timed per frame with CUDA events after warm-up, and reported as median and p99.

- End-to-end latency: Python + PyTorch against C++ + TensorRT FP16.
- Preprocessing: OpenCV on the CPU against the CUDA kernel.
- FP16 fidelity: the share of final detections that change compared with the PyTorch pipeline.

| Pipeline | Median (ms/frame) | p99 (ms/frame) |
|---|---|---|
| Python + PyTorch | – | – |
| C++ + TensorRT FP16 | – | – |

TensorRT engines are tied to the GPU model and the TensorRT version, so they are not committed. The build commands will be documented here.

## Getting started

The Python pipeline needs Ultralytics and OpenCV. Core ML inference needs macOS.

```bash
pip install -r requirements.txt
python main.py --source path/to/video.mp4
```

`--source` also accepts a camera index such as `0`. The annotated frames are shown in a window; press `q` to quit. By default the Core ML packages are loaded. On platforms without Core ML, pass the `.pt` weights with `--model-a` and `--model-b`.

**Weights.** Model weights are not tracked in git. Download them from the [v0.1.0 release](https://github.com/Ilker-Findik/FireDetection/releases/tag/v0.1.0) and put them in the repository root: `yolo26v2.pt` and `p2yolo12.pt` for PyTorch, the `.mlpackage` archives for Core ML, and `kaggleFirev2.pt` (the YOLOv12n baseline) for evaluation.

**Evaluation and demo.** `evaluate.py` scores the detectors and the fused pipeline on the dataset's test split. `tools/make_demo_gif.py` turns a short video clip into an annotated GIF.

## Repository layout

| Path | Contents |
|---|---|
| `main.py` | Both detectors, the fusion stage and the video loop |
| `evaluate.py` | Detector and pipeline metrics on the dataset’s test split |
| `tools/make_demo_gif.py` | Annotated GIF from a video clip |
| `unet/main.py` | Standalone U-Net segmentation demo on webcam input |
| `requirements.txt` | Python dependencies |

## Limitations

- The fused pipeline has no quantitative evaluation yet: no mAP on the fused output and no frame-rate measurement.
- The scale split between the two detectors is a design intent, not a measured effect.
- The stored metrics come from a training split that was not recorded and does not match the published one. The test split (4,306 images) has not been evaluated yet.

## License

The code in this repository is MIT licensed. See [LICENSE](LICENSE). It depends on Ultralytics, which is licensed under AGPL-3.0, and the weights are trained with it: check those terms before reusing them.
