from ultralytics import YOLO
import cv2
import time

model = YOLO("yolov8n.pt")  # nano model

cap = cv2.VideoCapture(0)

while True:
    start = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

    latency = (time.time() - start) * 1000
    cv2.putText(frame, f"Latency: {latency:.2f} ms",
                (10,30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255,0,0), 2)

    cv2.imshow("YOLO Edge Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
