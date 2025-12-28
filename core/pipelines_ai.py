# pipelines_ai.py
from __future__ import annotations

from collections import Counter
from typing import Callable, Tuple, List, Optional

from ui_overlay import set_popup, draw_shaded_boxes

# optional: if you already made this postprocess
try:
    from ai_postprocess import relabel_person_to_hand
except Exception:
    relabel_person_to_hand = None


def _boxes_iou(a, b) -> float:
    # a,b = (x,y,w,h)
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = aw * ah + bw * bh - inter
    return inter / ua if ua > 0 else 0.0


def _dedupe_overlapping_labels(dets, label_a: str, label_b: str, iou_thresh: float = 0.55):
    """
    If model predicts both label_a and label_b on essentially same box, keep the higher conf.
    Useful when hand/person confusion happens.
    """
    a = [d for d in dets if d.label == label_a]
    b = [d for d in dets if d.label == label_b]
    keep = []

    used_b = set()
    for da in a:
        best = None
        best_i = -1
        for i, db in enumerate(b):
            if i in used_b:
                continue
            iou = _boxes_iou(da.box, db.box)
            if iou > iou_thresh and (best is None or iou > best_i):
                best = (i, db)
                best_i = iou
        if best is None:
            keep.append(da)
        else:
            i, db = best
            used_b.add(i)
            keep.append(da if da.conf >= db.conf else db)

    for i, db in enumerate(b):
        if i not in used_b:
            keep.append(db)

    # add everything else
    for d in dets:
        if d.label not in (label_a, label_b):
            keep.append(d)

    return keep


def run_ai_pipeline(
    *,
    ai,
    frame,
    roi,
    W: int,
    H: int,
    active_intent: Optional[str],
    active_object: Optional[str],
    active_color: Optional[str],
    track_mode: str,
    is_box_color_fn: Callable,
    pick_focus_object_fn: Callable,
    ui,
    hand_engine=None,
    hand_iou_to_person: float = 0.40,
) -> Tuple[list, Optional[list], Optional[str]]:
    """
    Returns:
      dets: list of detections (YOLO + HAND as pseudo-dets)
      boxes: list[(x,y,w,h)] or None
      label: str or None
    """

    dets, _ts = ai.detect(frame, roi=roi, force=False)

    # If you had a "person->hand" relabel step, keep it optional
    if relabel_person_to_hand is not None:
        try:
            dets = relabel_person_to_hand(dets, frame, W, H)
        except Exception:
            pass

    # --- ADD HAND DETECTIONS AS SEPARATE DETS ---
    hand_dets = []
    if hand_engine is not None:
        try:
            hands = hand_engine.detect(frame, roi=roi)  # <- adjust if your API differs
        except AttributeError:
            # fallback if engine uses .analyze()
            hands = hand_engine.analyze(frame) if hasattr(hand_engine, "analyze") else []
        except Exception:
            hands = []

        for hi, h in enumerate(hands or []):
            # expecting h.box = (x,y,w,h)
            box = getattr(h, "box", None)
            if not box:
                continue
            score = float(getattr(h, "score", 1.0))
            # Create a YOLO-like lightweight object
            hand_dets.append(type("Det", (), {"label": "hand", "conf": score, "box": box}))

    # Merge: YOLO dets + hands
    dets = list(dets) + list(hand_dets)

    # If a hand overlaps a person a lot, keep BOTH (you want object+hand),
    # but prevent the classic "hand becomes person" in cases where there's no body:
    # we do a small de-dupe between 'person' and 'hand' only when overlap is high,
    # but we keep whichever has higher confidence *for that region*.
    dets = _dedupe_overlapping_labels(dets, "person", "hand", iou_thresh=hand_iou_to_person)

    # Filter by object name only when NOT tracking
    if active_object and track_mode == "off":
        dets = [d for d in dets if d.label == active_object]

    # Filter by color only when NOT tracking
    if active_color and track_mode == "off":
        dets = [d for d in dets if is_box_color_fn(frame, d.box, active_color)]

    boxes = None
    label = None

    # Scene summary popup
    if active_intent == "scene_describe":
        if not dets:
            desc = "I don't see any recognizable objects right now."
        else:
            c = Counter([d.label for d in dets])
            top = c.most_common(8)
            parts = [f"{k}({v})" for k, v in top]
            desc = "I can see: " + ", ".join(parts)
            if len(c) > 8:
                desc += f"\n+ {len(c)-8} more categories"
        set_popup(ui, desc, seconds=4.0)
        ui.answer = "Scene summary shown (top-right)."

    # Show all detections shaded
    if active_intent == "show_detections":
        all_d = [{"box": d.box, "label": d.label, "conf": float(d.conf)} for d in dets]
        draw_shaded_boxes(frame, all_d, alpha=0.18, label=True)
        ui.answer = f"Detections shown: {len(dets)}"

    # Focus modes
    if active_intent in ("focus_center", "focus_largest"):
        mode = "center" if active_intent == "focus_center" else "largest"
        focus = pick_focus_object_fn(dets, W, H, mode=mode)
        if focus:
            boxes = [focus.box]
            label = f"FOCUS: {focus.label}"
            ui.answer = f"Focus {mode}: {focus.label} ({focus.conf:.2f})"
        else:
            ui.answer = "No objects detected to focus."

    # Normal AI list/count/highlight
    elif active_intent in ("ai_list", "ai_count", "ai_highlight"):
        boxes = [d.box for d in dets]
        label = "AI"

        if active_intent == "ai_count":
            name = active_object if active_object else "object(s)"
            ui.answer = f"{len(dets)} {name} detected (local)."

        elif active_intent == "ai_list":
            if not dets:
                ui.answer = "No objects detected right now (local)."
            else:
                c = Counter([d.label for d in dets])
                parts = [f"{k}({v})" for k, v in c.most_common(10)]
                ui.answer = "Detected: " + ", ".join(parts)

        elif active_intent == "ai_highlight":
            target = active_object if active_object else "objects"
            ui.answer = f"Highlighting {target} (local)."

    return dets, boxes, label