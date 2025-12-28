# spatial.py
import math

def pick_focus_object(dets, frame_w: int, frame_h: int, mode: str = "center"):
    """
    dets: list of AIDetection {label, conf, box=(x,y,w,h)}
    mode: "center" picks closest-to-center, "largest" picks biggest area
    """
    if not dets:
        return None

    cx, cy = frame_w / 2.0, frame_h / 2.0

    best = None
    best_score = None

    for d in dets:
        x, y, w, h = d.box
        bx, by = x + w / 2.0, y + h / 2.0
        area = w * h

        if mode == "largest":
            score = area
        else:
            # smaller is better
            score = math.hypot(bx - cx, by - cy)

        if best is None or ((mode == "largest" and score > best_score) or (mode != "largest" and score < best_score)):
            best = d
            best_score = score

    return best