import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Model yükleme
MODEL_PATH = "unet.h5"
model = load_model(MODEL_PATH)

# Model input boyutunu al (genellikle 256x256 veya 128x128)
INPUT_SIZE = model.input_shape[1:3]  # (height, width)
print(f"Model input boyutu: {INPUT_SIZE}")

def preprocess_frame(frame):
    """Kareyi model için hazırla"""
    # Boyutlandır
    resized = cv2.resize(frame, (INPUT_SIZE[1], INPUT_SIZE[0]))
    # Normalize et (0-1 aralığına)
    normalized = resized.astype(np.float32) / 255.0
    # Batch boyutu ekle
    batched = np.expand_dims(normalized, axis=0)
    return batched

def postprocess_mask(mask, original_shape):
    """Maskeyi orijinal boyuta geri getir"""
    # Batch ve kanal boyutunu kaldır
    if len(mask.shape) == 4:
        mask = mask[0]
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    
    # Orijinal boyuta yeniden boyutlandır
    mask_resized = cv2.resize(mask, (original_shape[1], original_shape[0]))
    
    # Binary mask oluştur (threshold uygula)
    binary_mask = (mask_resized > 0.5).astype(np.uint8) * 255
    return binary_mask

def overlay_mask(frame, mask, color=(0, 0, 255), alpha=0.5):
    """Maskeyi orijinal görüntü üzerine bindir"""
    # Renkli overlay oluştur
    overlay = frame.copy()
    overlay[mask > 0] = color
    
    # Alpha blending
    output = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)
    return output

def draw_contours(frame, mask):
    """Alev bölgelerinin konturlarını çiz"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:  # Küçük gürültüleri filtrele
            # Kontur çiz
            cv2.drawContours(frame, [contour], -1, (0, 255, 255), 2)
            
            # Bounding box çiz
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, "ALEV!", (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return frame, len(contours)

def main():
    # Webcam'i başlat
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Webcam açılamadı!")
        return
    
    print("Alev tespiti başladı. Çıkmak için 'q' tuşuna basın.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Kare okunamadı!")
            break
        
        # Kareyi işle
        preprocessed = preprocess_frame(frame)
        
        # Model tahmini
        prediction = model.predict(preprocessed, verbose=0)
        
        # Maskeyi işle
        mask = postprocess_mask(prediction, frame.shape[:2])
        
        # Görselleştirme
        output = overlay_mask(frame, mask, color=(0, 0, 255), alpha=0.4)
        output, fire_count = draw_contours(output, mask)
        
        # Durum bilgisi ekle
        status = "ALEV TESPIT EDILDI!" if fire_count > 0 else "Guvenli"
        color = (0, 0, 255) if fire_count > 0 else (0, 255, 0)
        cv2.putText(output, status, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Göster
        cv2.imshow("Alev Tespiti - U-Net", output)
        cv2.imshow("Maske", mask)
        
        # Çıkış kontrolü
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Temizlik
    cap.release()
    cv2.destroyAllWindows()
    print("Program sonlandırıldı.")

if __name__ == "__main__":
    main()
