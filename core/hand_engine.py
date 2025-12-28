# hand_engine.py
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class HandDet:
    label: str
    conf: float
    box: tuple[int, int, int, int]  # x,y,w,h


class HandEngine:
    """
    Lightweight hand detector:
    - skin mask in YCrCb
    - contour filtering
    - returns up to max_hands boxes
    """
    def __init__(self, max_hands: int = 2):
        self.max_hands = max_hands

    def detect(self, frame_bgr) -> list[HandDet]:
        H, W = frame_bgr.shape[:2]

        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)

        # Skin range (broad). You can tune these if needed.
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))

        # Clean up mask
        mask = cv2.GaussianBlur(mask, (7, 7), 0)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Find contours
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dets: list[HandDet] = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            area_r = area / float(W * H + 1e-6)
            ar = w / float(h + 1e-6)

            # Filter out tiny noise + huge full-frame blobs
            if area_r < 0.01 or area_r > 0.60:
                continue

            # Hands tend to be "blob-ish" but not ultra wide/tall
            if ar < 0.18 or ar > 3.5:
                continue

            # Avoid "mostly face" at top center: crude filter
            cx = x + w * 0.5
            cy = y + h * 0.5
            if cy < 0.12 * H and (0.35 * W) < cx < (0.65 * W):
                continue

            # Confidence proxy = skin density inside bbox
            roi = mask[y:y+h, x:x+w]
            skin_ratio = float((roi > 0).sum()) / float(roi.size + 1e-6)
            if skin_ratio < 0.20:
                continue

            conf = min(0.99, max(0.30, skin_ratio))
            dets.append(HandDet(label="hand", conf=conf, box=(x, y, w, h)))

        # Keep biggest hands first
        dets.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
        return dets[: self.max_hands]