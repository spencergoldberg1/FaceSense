"""Face detection with the Haar cascade that ships with OpenCV."""

import cv2
import numpy as np


def detect_faces(image):
    """Return (left, top, right, bottom) boxes for frontal faces, largest first."""
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = np.array(image.convert("L"))
    found = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    boxes = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in found]
    return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
