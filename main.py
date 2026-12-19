from ultralytics import YOLO
import cv2
import numpy as np

def nms_single_class(boxes, scores, iou_threshold=0.45):
    """Classic NMS for one class; returns the indices of the kept boxes."""
    if len(boxes) == 0:
        return []

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="stable")  # stable: ties keep input order, same as the C++ port
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]

        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

        order = rest[iou <= iou_threshold]

    return keep

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def calculate_intersection(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)

def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

def containment_suppression(boxes, scores, classes, model_ids, ioa_thr=0.75, score_margin=0.03):
    """Remove boxes that sit inside a better box of the same class (intersection over the smaller area)."""
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int32)
    model_ids = np.asarray(model_ids, dtype=np.int32)

    order = np.argsort(-scores, kind="stable")
    keep = []

    for idx in order:
        remove_idx = None
        suppressed = False

        for kept in keep:
            if classes[idx] != classes[kept]:
                continue

            inter = calculate_intersection(boxes[idx], boxes[kept])
            if inter <= 0:
                continue

            area_idx = box_area(boxes[idx]) + 1e-6
            area_kept = box_area(boxes[kept]) + 1e-6
            ioa_small = inter / min(area_idx, area_kept)

            if ioa_small < ioa_thr:
                continue

            if scores[idx] + score_margin < scores[kept]:
                suppressed = True
                break

            same_score = abs(scores[idx] - scores[kept]) <= score_margin
            if same_score:
                if model_ids[idx] < model_ids[kept]:
                    remove_idx = kept
                    break
                if area_idx >= area_kept:
                    remove_idx = kept
                    break
                suppressed = True
                break

            if scores[idx] > scores[kept] + score_margin:
                remove_idx = kept
                break

        if suppressed:
            continue

        if remove_idx is not None:
            keep.remove(remove_idx)
        keep.append(idx)

    keep = np.array(keep, dtype=np.int32)
    return boxes[keep], scores[keep], classes[keep], model_ids[keep]

def filter_oversized_smoke(boxes, scores, classes, model_ids, frame_shape,
                           smoke_class_id, max_area_ratio=0.80, min_score_to_keep=0.70):
    """Drop low-confidence smoke boxes that cover almost the whole frame."""
    if len(boxes) == 0:
        return boxes, scores, classes, model_ids

    frame_h, frame_w = frame_shape[:2]
    frame_area = float(frame_h * frame_w) + 1e-6

    keep_indices = []
    for idx, (box, score, cls) in enumerate(zip(boxes, scores, classes)):
        if cls != smoke_class_id:
            keep_indices.append(idx)
            continue

        area_ratio = box_area(box) / frame_area
        if area_ratio > max_area_ratio and score < min_score_to_keep:
            continue

        keep_indices.append(idx)

    keep_indices = np.array(keep_indices, dtype=np.int32)
    return boxes[keep_indices], scores[keep_indices], classes[keep_indices], model_ids[keep_indices]

def fuse_detections(boxes, scores, classes, model_ids, frame_shape, smoke_class_id, nms_iou=0.45, cross_class_iou=0.6):
    """Merge the outputs of both models with class-wise NMS, then resolve fire/smoke conflicts."""
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int32)
    model_ids = np.asarray(model_ids, dtype=np.int32)

    selected = []

    # 1) Class-wise NMS over the boxes of both models
    for cls in np.unique(classes):
        idx = np.where(classes == cls)[0]
        if idx.size == 0:
            continue

        keep_local = nms_single_class(boxes[idx], scores[idx], iou_threshold=nms_iou)
        selected.extend(idx[keep_local].tolist())

    if len(selected) == 0:
        return np.array([]), np.array([]), np.array([])

    selected = np.array(selected, dtype=np.int32)

    # 2) Remove nested boxes that survived NMS (intersection over the smaller area)
    boxes_sel = boxes[selected]
    scores_sel = scores[selected]
    classes_sel = classes[selected]
    model_ids_sel = model_ids[selected]

    boxes_sel, scores_sel, classes_sel, model_ids_sel = containment_suppression(
        boxes_sel, scores_sel, classes_sel, model_ids_sel,
        ioa_thr=0.75,
        score_margin=0.03,
    )

    # 3) Drop oversized, low-confidence smoke boxes
    boxes_sel, scores_sel, classes_sel, model_ids_sel = filter_oversized_smoke(
        boxes_sel, scores_sel, classes_sel, model_ids_sel,
        frame_shape=frame_shape,
        smoke_class_id=smoke_class_id,
        max_area_ratio=0.80,
        min_score_to_keep=0.70,
    )

    if len(boxes_sel) == 0:
        return np.array([]), np.array([]), np.array([])

    # 4) When a fire box and a smoke box cover the same region, keep one of them:
    #    the higher confidence wins; on a tie, the box of model 0 (detector A) is kept.
    order = np.argsort(-scores_sel, kind="stable")
    final_keep = []

    for idx in order:
        suppressed = False
        for kept in final_keep:
            if classes_sel[idx] == classes_sel[kept]:
                continue

            iou = calculate_iou(boxes_sel[idx], boxes_sel[kept])
            if iou >= cross_class_iou:
                if scores_sel[idx] > scores_sel[kept] + 1e-6:
                    final_keep.remove(kept)
                    break
                if abs(scores_sel[idx] - scores_sel[kept]) <= 1e-6 and model_ids_sel[idx] < model_ids_sel[kept]:
                    final_keep.remove(kept)
                    break
                suppressed = True
                break

        if not suppressed:
            final_keep.append(idx)

    final_keep = np.array(final_keep, dtype=np.int32)
    return boxes_sel[final_keep], scores_sel[final_keep], classes_sel[final_keep]

def load_models(model_a='models/detector_a_yolo26n.pt', model_b='models/detector_b_yolo12n_p2.pt'):
    # Two models: A = YOLO26n (640 px), B = YOLOv12n with a P2 head (416 px)
    a = YOLO(model_a, task='detect')
    b = YOLO(model_b, task='detect')
    # In the Kaggle D-Fire models 0 = smoke and 1 = fire; the order is read from the model, never typed in.
    if b.names != a.names:
        raise ValueError(f"The class order of the two models differs: {a.names} / {b.names}")
    smoke_id = next(k for k, v in a.names.items() if v == 'smoke')
    return a, b, a.names, smoke_id


def run_detectors(frame, model_a, model_b, conf=0.25):
    """Both detectors on one frame. Returns [(boxes, scores, classes)] for A, then B."""
    per_model = []
    for model, imgsz in ((model_a, 640), (model_b, 416)):
        # rect=False: square letterbox, the same input geometry as the fixed-size TensorRT engines
        r = model.predict(source=frame, imgsz=imgsz, conf=conf, verbose=False, rect=False)[0]
        per_model.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                          r.boxes.cls.cpu().numpy().astype(int)))
    return per_model


def fuse(per_model, frame_shape, smoke_id):
    all_boxes, all_scores, all_classes, all_model_ids = [], [], [], []
    for model_id, (b, s, c) in enumerate(per_model):
        all_boxes.extend(b)
        all_scores.extend(s)
        all_classes.extend(c)
        all_model_ids.extend([model_id] * len(b))
    if len(all_boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    return fuse_detections(all_boxes, all_scores, all_classes, all_model_ids, frame_shape,
                           smoke_class_id=smoke_id, nms_iou=0.45, cross_class_iou=0.6)


def detect(frame, model_a, model_b, smoke_id, conf=0.25):
    return fuse(run_detectors(frame, model_a, model_b, conf), frame.shape, smoke_id)


SMOKE_COLOR, FIRE_COLOR = (255, 200, 0), (0, 0, 255)  # BGR: light blue for smoke, red for fire


def overlaps(a, b):
    return b is not None and a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def draw(frame, boxes, scores, classes, names, smoke_id, caption=""):
    """Boxes with filled labels, and an optional caption in the top-left corner. Line width and
    text size follow the frame width. A label that would leave the frame or cover the caption
    goes inside its box, at the top left. Same drawing as draw() in cpp/src/main.cpp."""
    h, w = frame.shape[:2]
    s = w / 1280
    thick = max(2, round(4 * s))
    font, font_scale, font_thick = cv2.FONT_HERSHEY_SIMPLEX, 1.25 * s, max(1, round(2 * s))
    pad = max(2, round(6 * s))
    cap = None
    if caption:
        (cw, ch), cbase = cv2.getTextSize(caption, font, font_scale, font_thick)
        cap = (0, 0, cw + 2 * pad, ch + cbase + 2 * pad)
    for box, score, cls in zip(boxes, scores, classes):
        x1, y1, x2, y2 = map(int, box)
        color, ink = (SMOKE_COLOR, (0, 0, 0)) if cls == smoke_id else (FIRE_COLOR, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        text = f"{names[int(cls)]}: {score:.2f}"
        (tw, th), base = cv2.getTextSize(text, font, font_scale, font_thick)
        lw, lh = tw + 2 * pad, th + base + 2 * pad
        lx, ly = min(max(x1, 0), w - lw), y1 - lh  # above the box
        if ly < 0 or overlaps((lx, ly, lx + lw, ly + lh), cap):
            ly = max(y1, 0)  # inside the box
            if overlaps((lx, ly, lx + lw, ly + lh), cap):
                ly = cap[3]
        cv2.rectangle(frame, (lx, ly), (lx + lw - 1, ly + lh - 1), color, cv2.FILLED)  # same pixels as cv::Rect
        cv2.putText(frame, text, (lx + pad, ly + pad + th), font, font_scale, ink, font_thick, cv2.LINE_AA)
    if cap is not None:
        cv2.rectangle(frame, (cap[0], cap[1]), (cap[2] - 1, cap[3] - 1), (0, 0, 0), cv2.FILLED)
        cv2.putText(frame, caption, (pad, pad + ch), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)
    return frame


def run_detection(video_path, model_path='models/detector_a_yolo26n.pt',
                  large_model_path='models/detector_b_yolo12n_p2.pt'):
    model_a, model_b, names, smoke_id = load_models(model_path, large_model_path)
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        boxes, scores, classes = detect(frame, model_a, model_b, smoke_id)
        cv2.imshow('Fire Detection', draw(frame, boxes, scores, classes, names, smoke_id))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fire and smoke detection with two YOLO detectors")
    parser.add_argument("--source", required=True, help="video file path or camera index")
    parser.add_argument("--model-a", default="models/detector_a_yolo26n.pt", help="detector A (640 px)")
    parser.add_argument("--model-b", default="models/detector_b_yolo12n_p2.pt", help="detector B (416 px)")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    run_detection(source, model_path=args.model_a, large_model_path=args.model_b)
