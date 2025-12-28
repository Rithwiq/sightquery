# ui_overlay.py
from dataclasses import dataclass
import time
import cv2
import textwrap


@dataclass
class UIState:
    typed: str = ""
    last_query: str = ""
    answer: str = ""
    status: str = ""
    alert: str = ""
    alert_until: float = 0.0

    # popup (top-right)
    popup_text: str = ""
    popup_until: float = 0.0

    # HUD extras (optional)
    mode: str = ""          # e.g., "TRACK:PEOPLE" / "FACE" / "AI"
    hint: str = ""          # small hint line under input
    fps: float = 0.0        # set from main if you want (safe if unused)


def set_alert(ui: UIState, msg: str, seconds: float = 2.0) -> None:
    ui.alert = msg or ""
    ui.alert_until = time.time() + seconds


def set_popup(ui: UIState, text: str, seconds: float = 3.0) -> None:
    ui.popup_text = (text or "").strip()
    ui.popup_until = time.time() + seconds


# ----------------------------
# Drawing helpers
# ----------------------------
def _alpha_rect(img, x0, y0, x1, y1, alpha=0.55, color=(0, 0, 0)):
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _panel(img, x0, y0, x1, y1, alpha=0.60):
    # a minimal "glass" panel: dark fill + bright border
    _alpha_rect(img, x0, y0, x1, y1, alpha=alpha, color=(0, 0, 0))
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 2)


def _put(img, text, x, y, scale=0.55, thick=1, color=(230, 230, 230)):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _wrap_lines(text: str, width: int, max_lines: int):
    lines = []
    for para in (text or "").split("\n"):
        lines.extend(textwrap.wrap(para, width=width) or [""])
    return lines[:max_lines]


def _draw_chip(img, x0, y0, text: str):
    # chip-like label on HUD (approx rounded look via stacked rects)
    if not text:
        return 0
    pad_x = 10
    pad_y = 7
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.50
    thick = 1

    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    w = tw + pad_x * 2
    h = th + pad_y * 2

    x1 = x0 + w
    y1 = y0 + h

    _alpha_rect(img, x0, y0, x1, y1, alpha=0.55, color=(0, 0, 0))
    cv2.rectangle(img, (x0, y0), (x1, y1), (200, 200, 200), 1)
    _put(img, text, x0 + pad_x, y0 + pad_y + th, scale=scale, thick=2, color=(255, 255, 255))
    return w + 8


def _draw_popup(frame, text: str):
    if not text:
        return
    H, W = frame.shape[:2]

    lines = _wrap_lines(text, width=36, max_lines=10)

    pad = 12
    line_h = 22
    title_h = 24
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thick = 1

    maxw = 0
    for ln in lines:
        (tw, th), _ = cv2.getTextSize(ln, font, scale, thick)
        maxw = max(maxw, tw)

    box_w = maxw + pad * 2
    box_h = pad * 2 + title_h + line_h * len(lines)

    x1 = W - 16
    y0 = 16
    x0 = max(16, x1 - box_w)
    y1 = y0 + box_h

    _panel(frame, x0, y0, x1, y1, alpha=0.62)

    # header
    _put(frame, "SCENE", x0 + pad, y0 + pad + 16, scale=0.55, thick=2, color=(255, 255, 255))

    # body
    y = y0 + pad + title_h + 8
    for ln in lines:
        _put(frame, ln, x0 + pad, y, scale=0.55, thick=1, color=(235, 235, 235))
        y += line_h


def draw_shaded_boxes(frame, dets, alpha=0.22, label=True):
    """
    dets: list of dicts:
      { "box": (x,y,w,h), "label": str, "conf": float }
    """
    if not dets:
        return

    overlay = frame.copy()
    for d in dets:
        x, y, w, h = d["box"]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = x0 + max(0, w), y0 + max(0, h)

        # shaded fill + outline
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 255), -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 2)

        if label:
            txt = d.get("label", "obj")
            conf = d.get("conf", None)
            if conf is not None:
                txt = f"{txt} {conf:.2f}"
            _put(frame, txt, x0, max(18, y0 - 8), scale=0.55, thick=2, color=(255, 255, 255))

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# ----------------------------
# Main UI draw
# ----------------------------
def draw_ui(frame, ui: UIState, boxes=None, box_label=None, roi=None):
    out = frame.copy()
    H, W = out.shape[:2]

    # ROI outline (optional)
    if roi is not None:
        cv2.rectangle(out, (roi.x0, roi.y0), (roi.x1, roi.y1), (160, 160, 160), 2)

    # Simple boxes (legacy)
    if boxes:
        for (x, y, w, h) in boxes:
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 2)
            if box_label:
                _put(out, str(box_label), x, max(18, y - 8), scale=0.55, thick=2, color=(255, 255, 255))

    # ----------------------------
    # TOP HUD BAR
    # ----------------------------
    top_h = 58
    _panel(out, 12, 12, W - 12, 12 + top_h, alpha=0.45)

    # left: status
    status = (ui.status or "").strip()
    if status:
        _put(out, status[:120], 24, 12 + 24, scale=0.52, thick=1, color=(220, 220, 220))

    # left: answer (compact, 1 line)
    ans = (ui.answer or "").strip()
    if ans:
        _put(out, ans[:120], 24, 12 + 48, scale=0.60, thick=2, color=(255, 255, 255))

    # right: chips (mode + fps)
    x = W - 24
    y = 18
    chips = []
    if ui.mode:
        chips.append(ui.mode)
    if ui.fps and ui.fps > 0:
        chips.append(f"{ui.fps:.0f} FPS")

    for chip in chips[::-1]:
        # draw from right to left
        w_used = _draw_chip(out, x - 10 - 120, y, chip)  # temporary pos
        # recompute width accurately by drawing again at proper x
        # (simple trick: just draw at x - w_used)
        x -= w_used
        _draw_chip(out, x, y, chip)

    # ----------------------------
    # ALERT TOAST (top center)
    # ----------------------------
    if ui.alert and time.time() < ui.alert_until:
        msg = ui.alert[:90]
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
        w_box = min(W - 60, tw + 36)
        x0 = (W - w_box) // 2
        y0 = 12 + top_h + 10
        _panel(out, x0, y0, x0 + w_box, y0 + 44, alpha=0.60)
        _put(out, msg, x0 + 18, y0 + 30, scale=0.60, thick=2, color=(255, 255, 255))

    # ----------------------------
    # POPUP (top-right scene summary)
    # ----------------------------
    if ui.popup_text and time.time() < ui.popup_until:
        _draw_popup(out, ui.popup_text)

    # ----------------------------
    # BOTTOM COMMAND BAR
    # ----------------------------
    bar_h = 70
    y0 = H - bar_h - 12
    _panel(out, 12, y0, W - 12, H - 12, alpha=0.55)

    # input label + typed text
    _put(out, "QUERY", 24, y0 + 28, scale=0.55, thick=2, color=(255, 255, 255))

    typed = ui.typed or ""
    typed_show = typed[-90:]  # keep it readable
    _put(out, typed_show, 24, y0 + 56, scale=0.75, thick=2, color=(255, 255, 255))

    # fake cursor blink
    if int(time.time() * 2) % 2 == 0:
        (tw, th), _ = cv2.getTextSize(typed_show, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.line(out, (24 + tw + 6, y0 + 40), (24 + tw + 6, y0 + 60), (255, 255, 255), 2)

    # hint line (optional)
    if ui.hint:
        _put(out, ui.hint[:120], W - 360, y0 + 28, scale=0.52, thick=1, color=(210, 210, 210))

    return out