"""Export the two detectors to ONNX and check ONNX Runtime against PyTorch.

Exports batch 1, opset 17, static shape, simplified (Ultralytics runs onnxslim), with the raw
one-to-many head (nms not set, so YOLO26 is not exported end-to-end). Then runs the same
letterboxed test images through the fused PyTorch model and through ONNX Runtime, both FP32 on
the CPU, and records the largest output difference.

    python scripts/export_onnx.py --images D:/dev/data/smoke-fire-detection-yolo/data/test/images
"""

import argparse
import ast
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[1]


def letterbox_tensor(path, size):
    img = cv2.imread(str(path))
    img = LetterBox((size, size), auto=False)(image=img)
    x = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0
    return x


def export_one(pt, size, out_path):
    model = YOLO(pt)
    f = model.export(format="onnx", imgsz=size, batch=1, opset=17, simplify=True, dynamic=False,
                     device="cpu")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(f, out_path)
    return model


def onnx_info(path):
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    meta = {p.key: p.value for p in m.metadata_props}

    def shape(v):
        return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]

    return {
        "inputs": {v.name: shape(v) for v in m.graph.input},
        "outputs": {v.name: shape(v) for v in m.graph.output},
        "opset": max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")),
        "names": ast.literal_eval(meta["names"]),
        "end2end": meta.get("end2end"),
        "imgsz": ast.literal_eval(meta["imgsz"]),
    }


def compare(model, onnx_path, size, images):
    net = model.model.float().eval()
    if hasattr(net, "end2end"):
        net.end2end = False  # the head the ONNX file was exported with
    net = net.fuse(verbose=False)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    box_diff = score_diff = 0.0
    cand_same = 0
    for p in images:
        x = letterbox_tensor(p, size)
        with torch.no_grad():
            y = net(torch.from_numpy(x))
        y = (y[0] if isinstance(y, (list, tuple)) else y).numpy()
        z = sess.run(None, {in_name: x})[0]
        assert y.shape == z.shape, (y.shape, z.shape)
        box_diff = max(box_diff, float(np.abs(y[:, :4] - z[:, :4]).max()))
        score_diff = max(score_diff, float(np.abs(y[:, 4:] - z[:, 4:]).max()))
        cand_same += int(np.array_equal(y[0, 4:].max(0) > 0.25, z[0, 4:].max(0) > 0.25))
    return {
        "images": len(images),
        "max_abs_diff_box_px": box_diff,
        "max_abs_diff_score": score_diff,
        "images_with_same_candidates_at_conf_0.25": cand_same,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-a", default=str(ROOT / "models/detector_a_yolo26n.pt"))
    ap.add_argument("--model-b", default=str(ROOT / "models/detector_b_yolo12n_p2.pt"))
    ap.add_argument("--size-a", type=int, default=640)
    ap.add_argument("--size-b", type=int, default=416)
    ap.add_argument("--out-dir", default=str(ROOT / "models"))
    ap.add_argument("--images", required=True, help="image directory for the ONNX Runtime vs PyTorch check")
    ap.add_argument("--n", type=int, default=50, help="number of images (every k-th, sorted)")
    ap.add_argument("--json", default=str(ROOT / "results/onnx_check.json"))
    ap.add_argument("--only", nargs="+", default=["detector_a", "detector_b"], choices=["detector_a", "detector_b"])
    args = ap.parse_args()

    files = sorted(Path(args.images).glob("*.jpg"))
    images = files[:: max(1, len(files) // args.n)][: args.n]
    report = {"models": {}}
    if Path(args.json).exists():  # keep the entry of a model exported earlier
        report = json.loads(Path(args.json).read_text())
    report["env"] = {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "onnx": onnx.__version__,
                     "onnxruntime": ort.__version__, "device": "cpu", "precision": "FP32"}
    for key, pt, size in (("detector_a", args.model_a, args.size_a), ("detector_b", args.model_b, args.size_b)):
        if key not in args.only:
            continue
        out = Path(args.out_dir) / f"{key}_{size}.onnx"
        model = export_one(pt, size, out)
        info = onnx_info(out)
        info["file"] = out.name
        info["size_mb"] = round(out.stat().st_size / 2**20, 2)
        info["check"] = compare(model, out, size, images)
        report["models"][key] = info
        print(key, json.dumps(info, indent=1))

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", args.json)


if __name__ == "__main__":
    main()
