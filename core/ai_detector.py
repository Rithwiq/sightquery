# ai_detector.py
from dataclasses import dataclass
import time
import cv2

try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None

@dataclass
class AIDetection:
    label: str
    conf: float
    box: tuple[int, int, int, int]  # x,y,w,h

class AIDetector:
    """
    Local YOLO detector with throttling to keep CPU reasonable.
    """
    def __init__(self, model_name: str = "yolov8n.pt", min_interval_s: float = 0.7, conf: float = 0.35):
        if YOLO is None:
            raise RuntimeError("ultralytics not installed. Run: pip install ultralytics")
        self.model = YOLO(model_name)
        self.min_interval_s = float(min_interval_s)
        self.conf = float(conf)
        self._last_run = 0.0
        self._cache: list[AIDetection] = []
        self._cache_ts = 0.0

    def detect(self, frame_bgr, roi=None, force: bool = False) -> tuple[list[AIDetection], float]:
        now = time.time()
        if (not force) and (now - self._last_run < self.min_interval_s):
            return self._cache, self._cache_ts

        self._last_run = now

        H, W = frame_bgr.shape[:2]
        x0, y0, x1, y1 = 0, 0, W, H
        crop = frame_bgr
        if roi is not None:
            x0, y0, x1, y1 = roi.x0, roi.y0, roi.x1, roi.y1
            crop = frame_bgr[y0:y1, x0:x1]
            if crop.size == 0:
                self._cache = []
                self._cache_ts = now
                return self._cache, self._cache_ts

        # YOLO expects RGB
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        results = self.model.predict(crop_rgb, conf=self.conf, verbose=False)
        dets: list[AIDetection] = []

        if results and len(results) > 0:
            r = results[0]
            names = r.names  # class_id -> name
            if r.boxes is not None:
                for b in r.boxes:
                    cls_id = int(b.cls.item())
                    label = str(names.get(cls_id, str(cls_id)))
                    conf = float(b.conf.item())
                    xyxy = b.xyxy[0].tolist()
                    xA, yA, xB, yB = [int(v) for v in xyxy]
                    # shift back to full frame if ROI was used
                    xA += x0; xB += x0
                    yA += y0; yB += y0
                    dets.append(AIDetection(label=label, conf=conf, box=(xA, yA, xB - xA, yB - yA)))

        self._cache = dets
        self._cache_ts = now
        return dets, now