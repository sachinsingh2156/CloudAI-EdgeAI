import cv2
import numpy as np
import time

# Class labels MobileNet SSD can detect
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


def main():
    # Load pretrained MobileNet SSD model (Caffe)
    net = cv2.dnn.readNetFromCaffe(
        "models/MobileNetSSD_deploy.prototxt",
        "models/MobileNetSSD_deploy.caffemodel"

    )

    # Open default camera (0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    person_count_total = 0  # optional: total persons detected over the session

    while True:
        start = time.time()

        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from webcam.")
            break

        h, w = frame.shape[:2]

        # Prepare blob and perform forward pass
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=0.007843,
            size=(300, 300),
            mean=127.5
        )
        net.setInput(blob)
        detections = net.forward()

        frame_person_count = 0

        # Loop over detections
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > 0.5:
                idx = int(detections[0, 0, i, 1])
                if idx < 0 or idx >= len(CLASSES):
                    continue

                label = CLASSES[idx]

                # Count persons (optional enhancement)
                if label == "person":
                    frame_person_count += 1

                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                text = f"{label}: {confidence:.2f}"
                cv2.putText(
                    frame,
                    text,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        person_count_total += frame_person_count

        elapsed = time.time() - start
        latency_ms = elapsed * 1000
        fps = 1.0 / elapsed if elapsed > 0 else 0.0

        # Latency and FPS display
        cv2.putText(
            frame,
            f"Latency: {latency_ms:.2f} ms",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        # Show per-frame and total person count (optional)
        cv2.putText(
            frame,
            f"Persons (frame): {frame_person_count}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Persons (total): {person_count_total}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 0),
            2,
        )

        cv2.imshow("Edge Object Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        # ESC to exit
        if key == 27:
            break
        # Optional: save screenshot on 's'
        if key == ord("s"):
            timestamp = int(time.time())
            filename = f"screenshot_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved screenshot: {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

