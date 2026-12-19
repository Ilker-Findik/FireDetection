"""Turn a short clip of a video into the README demo GIF.

By default every frame goes through the Python pipeline (both detectors and the fusion
stage) before it is drawn. With --no-detect the video is taken as already annotated, for
example the output of the C++ / TensorRT app, and only converted.

Examples:
    python tools/make_demo_gif.py --source clip.mp4 --start 12 --seconds 8 --out assets/demo.gif
    python tools/make_demo_gif.py --source trt_annotated.mp4 --no-detect --out assets/demo.gif
    python tools/make_demo_gif.py --source trt_annotated.mp4 --no-detect --start 15 --seconds 4 \
        --width 640 --fps 8 --colors 224 --out assets/demo.gif      # the README GIF
"""
import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import detect, draw, load_models  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="assets/demo.gif")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--colors", type=int, default=256, help="palette size of each frame, at most 256")
    ap.add_argument("--label", default="", help="text drawn in the top-left corner")
    ap.add_argument("--no-detect", action="store_true")
    ap.add_argument("--model-a", default="models/detector_a_yolo26n.pt")
    ap.add_argument("--model-b", default="models/detector_b_yolo12n_p2.pt")
    args = ap.parse_args()

    model_a = model_b = names = smoke_id = None
    if not args.no_detect:
        model_a, model_b, names, smoke_id = load_models(args.model_a, args.model_b)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    step = max(1, round(src_fps / args.fps))
    wanted = int(args.seconds * args.fps)

    frames, i = [], 0
    while len(frames) < wanted:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            if not args.no_detect:
                boxes, scores, classes = detect(frame, model_a, model_b, smoke_id)
                frame = draw(frame, boxes, scores, classes, names, smoke_id)
            if args.label:
                cv2.putText(frame, args.label, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (args.width, round(h * args.width / w)), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(img.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT) if args.colors < 256
                          else img)
        i += 1
    cap.release()
    if not frames:
        raise SystemExit("no frames read; check --start and --seconds")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=round(1000 / args.fps),
                   loop=0, optimize=True)
    print(f"{out}: {len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
