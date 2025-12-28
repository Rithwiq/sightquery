# ai_postprocess.py
import cv2


def looks_like_bad_person(box, W, H) -> bool:
    """
    Heuristic: YOLO sometimes calls a close-up hand/arm a 'person'.
    We flag suspicious boxes so we can relabel to 'hand' or drop.
    """
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return True

    area_r = (w * h) / float(W * H + 1e-6)
    ar = w / float(h + 1e-6)

    # huge close-up blob (often hand/arm near camera)
    if area_r > 0.55:
        return True

    # tiny "person" detections are often noise
    if area_r < 0.01:
        return True

    # weird aspect ratios common for partial limbs
    if ar < 0.25 or ar > 2.8:
        return True

    return False


def classify_detached_hand(frame_bgr, box, W, H) -> bool:
    """
    Cheap "hand-like" check using skin-tone ratio + shape.
    No extra deps. Good enough for MVP.
    """
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return False

    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return False

    area_r = (w * h) / float(W * H + 1e-6)
    ar = w / float(h + 1e-6)

    # avoid extreme nonsense
    if area_r < 0.01 or area_r > 0.75:
        return False

    # skin ratio in YCrCb (broad range, lighting dependent)
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    skin_ratio = float((skin > 0).sum()) / float(skin.size + 1e-6)

    # if not enough skin-like pixels, don't call it a hand
    if skin_ratio < 0.18:
        return False

    # hands/arms often have weird aspect ratios (partial limb)
    if ar < 0.20 or ar > 3.2:
        return True

    # otherwise require stronger skin evidence
    return skin_ratio > 0.28


def relabel_person_to_hand(dets, frame_bgr, W, H):
    """
    For each detection:
      - if it's a suspicious 'person', try to relabel to 'hand'
      - else keep as-is
    If it's suspicious and not hand-like, drop it.
    """
    out = []
    for d in dets:
        if d.label != "person":
            out.append(d)
            continue

        if not looks_like_bad_person(d.box, W, H):
            out.append(d)
            continue

        # suspicious person: try hand
        if classify_detached_hand(frame_bgr, d.box, W, H):
            d.label = "hand"
            out.append(d)
        else:
            # drop the false person
            continue

    return out