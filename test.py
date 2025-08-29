import cv2
import time
import torch
from ultralytics import YOLO

MODEL_PATH = r"C:\Users\azizb\Desktop\head classificatsiya\runs\detect\train\weights\best.pt"

CAM_INDEX = 0

CONF_THRES = 0.25
IOU_THRES = 0.45
IMGSZ = 640
USE_GPU_IF_AVAILABLE = True


def main():
    # Qurilma tanlash (GPU bo‘lsa va ruxsat berilgan bo‘lsa)
    if USE_GPU_IF_AVAILABLE and torch.cuda.is_available():
        device = 0
        print("[INFO] CUDA topildi. GPU ishlatiladi.")
    else:
        device = "cpu"
        print("[INFO] CPU ishlatiladi.")

    # Modelni yuklash
    print("[INFO] Model yuklanmoqda:", MODEL_PATH)
    model = YOLO(MODEL_PATH)

    # Kamera ochish
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera ochilmadi (index={CAM_INDEX}). Boshqa raqamni sinab ko‘ring.")

    # Kameradan qulay o‘lcham olish
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    writer = None
    prev_time = time.time()
    names = model.names if hasattr(model, "names") else None

    print("[INFO] Boshladik. Chiqish uchun 'q' yoki ESC ni bosing.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Kadr olinmadi.")
            break

        # FPS hisoblash uchun vaqt
        now = time.time()
        dt = now - prev_time
        prev_time = now
        fps = 1.0 / dt if dt > 0 else 0.0

        # YOLO bilan inferensiya
        results = model(
            source=frame,
            imgsz=IMGSZ,
            conf=CONF_THRES,
            iou=IOU_THRES,
            device=device,
            verbose=False
        )

        # Chizish
        annotated = frame.copy()
        res = results[0]

        if res.boxes is not None:
            for box in res.boxes:
                xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                cls_id = int(box.cls[0]) if box.cls is not None else -1

                x1, y1, x2, y2 = map(int, xyxy)
                # Ramka
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Yorliq matn
                if names and 0 <= cls_id < len(names):
                    label_name = names[cls_id]
                    
                else:
                    label_name = f"id:{cls_id}"

                label = f"{label_name} {conf:.2f}"
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                y_text = max(y1, th + 6)
                cv2.rectangle(annotated, (x1, y_text - th - 6), (x1 + tw + 6, y_text + baseline - 2), (0, 255, 0), -1)
                cv2.putText(annotated, label, (x1 + 3, y_text - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

        # FPS ko‘rsatish
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        # Ko‘rsatish
        show_frame = annotated
        cv2.imshow("YOLO Face Detection (Webcam)", show_frame)


        # Tugatish tugmalari
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')): 
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
