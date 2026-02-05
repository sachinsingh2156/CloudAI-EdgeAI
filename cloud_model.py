import cv2
import requests
import base64
import time
import numpy as np

URL = "https://ea37b0caa4d25bc9a3.gradio.live"

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    _, buffer = cv2.imencode('.jpg', frame)
    img_bytes = buffer.tobytes()

    start = time.time()

    response = requests.post(
        URL,
        files={"file": img_bytes}
    )

    latency = (time.time() - start) * 1000
    print("Cloud Latency:", latency)

    cv2.imshow("Cloud Camera", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
