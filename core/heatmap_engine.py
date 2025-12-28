# heatmap_engine.py
import cv2
import numpy as np

class HeatmapEngine:
    def __init__(self, decay: float = 0.97):
        self.acc = None
        self.decay = decay

    def update(self, frame_bgr) -> None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        if self.acc is None:
            self.acc = np.zeros_like(gray, dtype=np.float32)

        # frame-to-frame edge-ish activity (cheap proxy)
        edges = cv2.Canny(gray, 40, 120).astype(np.float32) / 255.0

        self.acc *= self.decay
        self.acc += edges

    def overlay(self, frame_bgr, strength: float = 0.6):
        if self.acc is None:
            return frame_bgr

        heat = self.acc.copy()
        heat = heat / (heat.max() + 1e-6)
        heat_u8 = (heat * 255).astype("uint8")

        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
        out = cv2.addWeighted(frame_bgr, 1 - strength, colored, strength, 0)
        return out