from ultralytics import YOLO
import cv2
import numpy as np

def merge_boxes(boxes, scores, classes, iou_threshold=0.3, distance_threshold=80):
    """Yakın box'ları birleştir - büyük alev için tek box"""
    if len(boxes) == 0:
        return boxes, scores, classes
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    classes = np.array(classes)
    
    merged = []
    merged_scores = []
    merged_classes = []
    used = [False] * len(boxes)
    
    for i in range(len(boxes)):
        if used[i]:
            continue
        
        group = [i]
        used[i] = True
        
        # İteratif olarak yakın box'ları bul (zincir birleştirme)
        changed = True
        while changed:
            changed = False
            for j in range(len(boxes)):
                if used[j]:
                    continue
                if classes[i] != classes[j]:
                    continue
                
                # Gruptaki herhangi bir box'a yakın mı?
                for g in group:
                    iou = calculate_iou(boxes[g], boxes[j])
                    dist = calculate_distance(boxes[g], boxes[j])
                    if iou > iou_threshold or dist < distance_threshold:
                        group.append(j)
                        used[j] = True
                        changed = True
                        break
        
        group_boxes = boxes[group]
        x1 = np.min(group_boxes[:, 0])
        y1 = np.min(group_boxes[:, 1])
        x2 = np.max(group_boxes[:, 2])
        y2 = np.max(group_boxes[:, 3])
        
        merged.append([x1, y1, x2, y2])
        merged_scores.append(np.max(scores[group]))
        merged_classes.append(classes[group[0]])
    
    return np.array(merged), np.array(merged_scores), np.array(merged_classes)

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

def calculate_distance(box1, box2):
    c1 = ((box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2)
    c2 = ((box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2)
    return np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)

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
        
        # Model 1: Küçük alevler (yolo26)
        results1 = model_small.predict(source=frame, imgsz=640, conf=0.25, verbose=False)
        for result in results1:
            if result.boxes is not None and len(result.boxes) > 0:
                all_boxes.extend(result.boxes.xyxy.cpu().numpy())
                all_scores.extend(result.boxes.conf.cpu().numpy())
                all_classes.extend(result.boxes.cls.cpu().numpy())
        
        # Model 2: Büyük alevler (yolo12) - düşük imgsz ile
        results2 = model_large.predict(source=frame, imgsz=416, conf=0.25, verbose=False)
        for result in results2:
            if result.boxes is not None and len(result.boxes) > 0:
                all_boxes.extend(result.boxes.xyxy.cpu().numpy())
                all_scores.extend(result.boxes.conf.cpu().numpy())
                all_classes.extend(result.boxes.cls.cpu().numpy())
        
        if len(all_boxes) > 0:
            # Tüm box'ları birleştir
            merged_boxes, merged_scores, merged_classes = merge_boxes(
                all_boxes, all_scores, all_classes,
                iou_threshold=0.2,
                distance_threshold=80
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
