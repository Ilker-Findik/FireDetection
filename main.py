from ultralytics import YOLO
import cv2
import numpy as np

def nms_single_class(boxes, scores, iou_threshold=0.45):
    """Tek sınıf için klasik NMS uygula, seçilen index listesini döndür."""
    if len(boxes) == 0:
        return []

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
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
    """Aynı sınıfta, daha iyi bir box'ın içinde kalan kutuları temizle (IoA tabanlı)."""
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int32)
    model_ids = np.asarray(model_ids, dtype=np.int32)

    order = np.argsort(scores)[::-1]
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
                           smoke_class_id=1, max_area_ratio=0.80, min_score_to_keep=0.70):
    """Tüm frame'i kaplayan düşük güvenli smoke box'larını temizle."""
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

def fuse_detections(boxes, scores, classes, model_ids, frame_shape, nms_iou=0.45, cross_class_iou=0.6):
    """İki model çıktısını sınıf bazlı NMS ile birleştir, sonra fire/smoke çatışmasını çöz."""
    if len(boxes) == 0:
        return np.array([]), np.array([]), np.array([])

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int32)
    model_ids = np.asarray(model_ids, dtype=np.int32)

    selected = []

    # 1) Aynı sınıfta, iki modelden gelen üst üste kutuları azalt
    for cls in np.unique(classes):
        idx = np.where(classes == cls)[0]
        if idx.size == 0:
            continue

        keep_local = nms_single_class(boxes[idx], scores[idx], iou_threshold=nms_iou)
        selected.extend(idx[keep_local].tolist())

    if len(selected) == 0:
        return np.array([]), np.array([]), np.array([])

    selected = np.array(selected, dtype=np.int32)

    # 2) NMS'ten kaçan iç içe kutuları IoA ile temizle
    boxes_sel = boxes[selected]
    scores_sel = scores[selected]
    classes_sel = classes[selected]
    model_ids_sel = model_ids[selected]

    boxes_sel, scores_sel, classes_sel, model_ids_sel = containment_suppression(
        boxes_sel, scores_sel, classes_sel, model_ids_sel,
        ioa_thr=0.75,
        score_margin=0.03,
    )

    # 3) Aşırı büyük ve düşük güvenli smoke kutularını temizle
    boxes_sel, scores_sel, classes_sel, model_ids_sel = filter_oversized_smoke(
        boxes_sel, scores_sel, classes_sel, model_ids_sel,
        frame_shape=frame_shape,
        smoke_class_id=1,
        max_area_ratio=0.80,
        min_score_to_keep=0.70,
    )

    if len(boxes_sel) == 0:
        return np.array([]), np.array([]), np.array([])

    # 4) Fire ve smoke aynı bölgeyi kaplıyorsa tek kazanan kalsın
    #    Öncelik: yüksek confidence; eşitse small-model (0) tercih edilir.
    order = np.argsort(scores_sel)[::-1]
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

def run_detection(video_path, model_path='yolo26v2.pt'):
    # İki model: yolo12 büyük alevler, yolo26 küçük alevler
    model_small = YOLO(model_path)  # Küçük alevler için
    model_large = YOLO('p2yolo12.pt')  # Büyük alevler için (best12.pt de olabilir)
    
    cap = cv2.VideoCapture(video_path)
    class_names = model_small.names if hasattr(model_small, 'names') else {0: 'fire', 1: 'smoke'}
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        all_boxes = []
        all_scores = []
        all_classes = []
        all_model_ids = []
        
        # Model 1: Küçük alevler (yolo26)
        results1 = model_small.predict(source=frame, imgsz=640, conf=0.25, verbose=False)
        for result in results1:
            if result.boxes is not None and len(result.boxes) > 0:
                b = result.boxes.xyxy.cpu().numpy()
                s = result.boxes.conf.cpu().numpy()
                c = result.boxes.cls.cpu().numpy().astype(int)
                all_boxes.extend(b)
                all_scores.extend(s)
                all_classes.extend(c)
                all_model_ids.extend([0] * len(b))
        
        # Model 2: Büyük alevler (yolo12) - düşük imgsz ile
        results2 = model_large.predict(source=frame, imgsz=416, conf=0.25, verbose=False)
        for result in results2:
            if result.boxes is not None and len(result.boxes) > 0:
                b = result.boxes.xyxy.cpu().numpy()
                s = result.boxes.conf.cpu().numpy()
                c = result.boxes.cls.cpu().numpy().astype(int)
                all_boxes.extend(b)
                all_scores.extend(s)
                all_classes.extend(c)
                all_model_ids.extend([1] * len(b))
        
        if len(all_boxes) > 0:
            # Tüm box'ları NMS ile birleştir, sınıf çakışmasını çöz
            merged_boxes, merged_scores, merged_classes = fuse_detections(
                all_boxes, all_scores, all_classes,
                all_model_ids,
                frame.shape,
                nms_iou=0.45,
                cross_class_iou=0.6,
            )
            
            # Çiz
            for box, score, cls in zip(merged_boxes, merged_scores, merged_classes):
                x1, y1, x2, y2 = map(int, box)
                color = (128, 0, 0) if cls == 0 else (0, 0, 255)  # Fire: lacivert, Smoke: kırmızı
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                label = f"{class_names.get(int(cls), 'fire')}: {score:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        cv2.imshow('Fire Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_detection("fire03.mp4", model_path='yolo26v2.pt')


# from ultralytics import YOLO
# import torch


# model=YOLO('yolo26v2.pt')
# model.predict(source='fire03.mp4',imgsz=640,conf=0.25,show=True)