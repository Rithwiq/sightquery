# qr_engine.py
import cv2
from dataclasses import dataclass

@dataclass
class QRResult:
    data: str
    points: list[tuple[int, int]]  # polygon points

class QREngine:
    def __init__(self):
        self.det = cv2.QRCodeDetector()

    def detect(self, frame_bgr) -> list[QRResult]:
        data, pts, _ = self.det.detectAndDecode(frame_bgr)
        if pts is None or not data:
            return []
        pts = pts.astype(int).reshape(-1, 2)
        return [QRResult(data=data, points=[(int(x), int(y)) for x, y in pts])]