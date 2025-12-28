# motion_engine.py
import cv2
import numpy as np
from dataclasses import dataclass

@dataclass
class MotionStats:
    level: float          # 0..1-ish
    state: str            # "idle" | "active"
    sudden: bool          # spike event
    center_activity: float  # activity near center (0..1-ish)

class MotionEngine:
    def __init__(self, alpha: float = 0.08, spike_mult: float = 2.5):
        self.prev_gray = None
        self.ema = 0.0
        self.alpha = alpha
        self.spike_mult = spike_mult

    def update(self, frame_bgr) -> MotionStats:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        if self.prev_gray is None:
            self.prev_gray = gray
            return MotionStats(level=0.0, state="idle", sudden=False, center_activity=0.0)

        diff = cv2.absdiff(gray, self.prev_gray)
        self.prev_gray = gray

        # motion mask
        _, th = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

        # level (fraction of pixels moving)
        h, w = th.shape
        level = float(np.count_nonzero(th)) / float(h * w)

        # center activity (helps "object held up to camera" / intent)
        cx0, cy0 = w // 3, h // 3
        cx1, cy1 = 2 * w // 3, 2 * h // 3
        center = th[cy0:cy1, cx0:cx1]
        center_activity = float(np.count_nonzero(center)) / float(center.size)

        # EMA baseline + sudden spike
        if self.ema == 0.0:
            self.ema = level
        else:
            self.ema = (1 - self.alpha) * self.ema + self.alpha * level

        sudden = level > (self.ema * self.spike_mult + 0.002)
        state = "active" if level > 0.006 else "idle"

        return MotionStats(level=level, state=state, sudden=sudden, center_activity=center_activity)