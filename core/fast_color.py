# fast_color.py (only replace detect_color_boxes with this version)
import cv2
import numpy as np
from dataclasses import dataclass
from config import CFG, HSV_RANGES

@dataclass
class DetectionResult:
    color: str
    present: bool
    count: int
    boxes: list[tuple[int, int, int, int]]  # x,y,w,h in FULL FRAME coords
    mask_ratio: float

def _clean_mask(mask: np.ndarray) -> np.ndarray:
    k = CFG.morph_kernel
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=CFG.morph_iters)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=CFG.morph_iters)
    return mask

def _mask_for_color(hsv: np.ndarray, color: str) -> np.ndarray:
    if color == "red":
        lower1 = np.array([0, 70, 70], dtype=np.uint8)
        upper1 = np.array([10, 255, 255], dtype=np.uint8)
        lower2 = np.array([170, 70, 70], dtype=np.uint8)
        upper2 = np.array([179, 255, 255], dtype=np.uint8)
        m1 = cv2.inRange(hsv, lower1, upper1)
        m2 = cv2.inRange(hsv, lower2, upper2)
        return cv2.bitwise_or(m1, m2)

    rng = HSV_RANGES.get(color)
    if rng is None:
        return np.zeros(hsv.shape[:2], dtype=np.uint8)

    (lH, lS, lV), (uH, uS, uV) = rng
    lower = np.array([lH, lS, lV], dtype=np.uint8)
    upper = np.array([uH, uS, uV], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)

def detect_color_boxes(frame_bgr: np.ndarray, color: str, roi=None) -> DetectionResult:
    H, W = frame_bgr.shape[:2]

    x0, y0, x1, y1 = (0, 0, W, H)
    if roi is not None:
        x0, y0, x1, y1 = roi.x0, roi.y0, roi.x1, roi.y1

    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return DetectionResult(color=color, present=False, count=0, boxes=[], mask_ratio=0.0)

    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    raw_mask = _mask_for_color(hsv, color)
    mask = _clean_mask(raw_mask)

    mask_ratio = float(np.count_nonzero(mask)) / float(h * w)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < CFG.min_contour_area or area > CFG.max_contour_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # shift back to full-frame coordinates
        boxes.append((x + x0, y + y0, bw, bh))

    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    present = len(boxes) > 0
    return DetectionResult(color=color, present=present, count=len(boxes), boxes=boxes, mask_ratio=mask_ratio)