# main.py
import cv2
import time

from config import CFG
from query_router import parse_query
from roi import get_named_roi
from fast_color import detect_color_boxes
from stability import CountStabilizer
from rules_engine import RulesEngine
from ui_overlay import UIState, draw_ui, set_alert

from ai_detector import AIDetector
from qr_engine import QREngine
from motion_engine import MotionEngine
from heatmap_engine import HeatmapEngine
from ocr_engine import OCREngine
from spatial import pick_focus_object
from hand_engine import HandEngine

from face_engine import FaceEngine
from emotion_engine import EmotionEngine

from tracker import IoUTracker
from zones import default_zones
from events import EventEngine

from pipelines_ai import run_ai_pipeline
from pipelines_track import run_tracking_pipeline
from pipelines_face import run_face_pipeline

try:
    from open_vocab import OpenVocabIdentifier
except Exception:
    OpenVocabIdentifier = None


def _apply_camera_settings(cap: cv2.VideoCapture) -> None:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.frame_height)


def _handle_key(ui: UIState, key: int) -> tuple[UIState, bool]:
    submitted = False
    if key == -1:
        return ui, submitted
    if key == 27:
        raise SystemExit
    if key in (10, 13):
        ui.last_query = ui.typed.strip()
        ui.typed = ""
        submitted = True
        return ui, submitted
    if key in (8, 127, 255):
        ui.typed = ui.typed[:-1]
        return ui, submitted
    if 32 <= key <= 126:
        ui.typed += chr(key)
    return ui, submitted


def _is_box_color(frame_bgr, box, color: str, ratio_thresh: float = 0.06) -> bool:
    x, y, w, h = box
    H, W = frame_bgr.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(W, x + w)
    y1 = min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return False

    class _TmpROI:
        def __init__(self, x0, y0, x1, y1):
            self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1

    det = detect_color_boxes(frame_bgr, color, roi=_TmpROI(x0, y0, x1, y1))
    return det.mask_ratio >= ratio_thresh


def main():
    cap = cv2.VideoCapture(CFG.cam_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check macOS camera permissions and cam_index in config.py")

    _apply_camera_settings(cap)
    cv2.namedWindow("SightQuery", cv2.WINDOW_NORMAL)

    ui = UIState()

    # Active query state
    active_color = None
    active_region = None
    active_object = None
    active_intent = None

    # FAST lane (kept for future use)
    stabilizers: dict[tuple[str, str | None], CountStabilizer] = {}
    rules = RulesEngine(cooldown_s=2.0)

    # AI lane
    ai = AIDetector(model_name="yolov8n.pt", min_interval_s=0.7, conf=0.35)

    # engines
    qr = QREngine()
    motion = MotionEngine()
    heat = HeatmapEngine(decay=0.97)
    ocr = OCREngine()
    hand = HandEngine(max_hands=2)

    # FACE
    face = FaceEngine(max_faces=4)
    emo = EmotionEngine()
    face_mode = False

    # TRACKING + events
    tracker = IoUTracker(iou_match=0.25, max_missed=12, trail_len=30)
    eveng = EventEngine(loiter_s=8.0, run_speed_px_s=260.0)
    zones = None
    recent_events = []

    track_mode = "off"       # off | people | objects
    identify_mode = False

    # open vocab
    ID_LABELS = [
        "phone", "laptop", "tablet", "keyboard", "mouse", "monitor", "tv",
        "speaker", "microphone", "camera", "mirror", "fire extinguisher",
        "helmet", "safety vest", "hard hat", "backpack", "toolbox",
        "water puddle", "smoke", "flame", "pipe", "valve", "cable"
    ]
    identifier = None
    if OpenVocabIdentifier is not None:
        try:
            identifier = OpenVocabIdentifier(ID_LABELS, min_interval_s=0.8)
        except Exception:
            identifier = None

    heatmap_enabled = False
    last_ocr_ts = 0.0
    last_qr_ts = 0.0

    ui.status = (
        "ENTER=query | ESC=quit | Examples: "
        "'tell me what you see' | 'what have you detected' | "
        "'track people' | 'track objects' | 'track off' | 'identify on' | 'events' | "
        "'face tracking' | 'read text' | 'scan qr' | 'heatmap on'"
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            ui.answer = "Camera read failed."
            cv2.imshow("SightQuery", draw_ui(frame, ui))
            if cv2.waitKey(1) == 27:
                break
            continue

        now = time.time()
        mstats = motion.update(frame)

        if heatmap_enabled:
            heat.update(frame)

        key = cv2.waitKey(1)
        ui, submitted = _handle_key(ui, key)

        H, W = frame.shape[:2]
        if zones is None:
            zones = default_zones(W, H)

        # Query submit
        if submitted and ui.last_query:
            pq = parse_query(ui.last_query)
            active_color = pq.color
            active_region = pq.region
            active_object = pq.object_name
            active_intent = pq.intent

            # face
            if pq.intent == "face_track":
                face_mode = True
                set_alert(ui, "Face mode enabled")
                ui.answer = "Face tracking ON."
            elif pq.intent == "face_off":
                face_mode = False
                set_alert(ui, "Face mode disabled")
                ui.answer = "Face tracking OFF."

            # tracking
            elif pq.intent == "track_people":
                track_mode = "people"
                set_alert(ui, "Tracking: people")
                ui.answer = "Tracking ON (people)."
            elif pq.intent == "track_objects":
                track_mode = "objects"
                set_alert(ui, "Tracking: objects")
                ui.answer = "Tracking ON (objects)."
            elif pq.intent == "track_off":
                track_mode = "off"
                tracker.tracks.clear()
                recent_events.clear()
                set_alert(ui, "Tracking off")
                ui.answer = "Tracking OFF."

            # identify
            elif pq.intent == "identify_on":
                identify_mode = True
                if identifier is None:
                    ui.answer = "Identify ON requested, but OpenVocabIdentifier unavailable."
                    set_alert(ui, "Identify unavailable")
                else:
                    ui.answer = "Identify ON (open-vocab)."
                    set_alert(ui, "Identify enabled")
            elif pq.intent == "identify_off":
                identify_mode = False
                ui.answer = "Identify OFF."
                set_alert(ui, "Identify disabled")

            # events status
            elif pq.intent == "events_status":
                if not recent_events:
                    ui.answer = "No recent events."
                else:
                    tail = recent_events[-5:]
                    ui.answer = "Recent: " + " | ".join([e.message for e in tail])

            # heatmap
            elif pq.intent == "heatmap_on":
                heatmap_enabled = True
                set_alert(ui, "Heatmap enabled")
                ui.answer = "Heatmap ON."
            elif pq.intent == "heatmap_off":
                heatmap_enabled = False
                set_alert(ui, "Heatmap disabled")
                ui.answer = "Heatmap OFF."

            # motion
            elif pq.intent == "motion_status":
                ui.answer = f"Motion: {mstats.state} | level={mstats.level:.4f} | sudden={mstats.sudden}"

            # qr / ocr prompts handled later
            elif pq.intent == "qr_scan":
                ui.answer = "Scanning for QR…"
                set_alert(ui, "QR scan mode")
            elif pq.intent == "ocr_read":
                ui.answer = "OCR ready. Press ENTER again to read."
                set_alert(ui, "OCR mode")

            else:
                if pq.intent in ("scene_describe", "show_detections") or (pq.intent and pq.intent.startswith("ai_")):
                    ui.answer = "OK — running detection (local)."

        roi = get_named_roi(active_region, W, H) if active_region else None

        # Face mode overlay
        if face_mode:
            run_face_pipeline(frame, face, emo, ui)

        # QR detection
        qrs = qr.detect(frame)
        if qrs:
            pts = qrs[0].points
            for i in range(len(pts)):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % len(pts)]
                cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

            if active_intent == "qr_scan" and (now - last_qr_ts > 1.0):
                last_qr_ts = now
                ui.answer = f"QR: {qrs[0].data[:100]}"
                set_alert(ui, "QR detected")

        # OCR on demand
        if submitted and active_intent == "ocr_read":
            if now - last_ocr_ts < 1.5:
                ui.answer = "OCR cooling down…"
            else:
                last_ocr_ts = now
                txt = ocr.read(frame)
                ui.answer = txt if txt else "No readable text found."

        # AI detection needed when tracking OR user asks AI/scene/detections/focus
        dets = []
        need_ai = (track_mode != "off") or (active_intent in (
            "ai_list", "ai_count", "ai_highlight",
            "focus_center", "focus_largest",
            "scene_describe", "show_detections"
        ))

        boxes = None
        label = None

        if need_ai:
            dets, boxes, label = run_ai_pipeline(
                ai=ai,
                frame=frame,
                roi=roi,
                W=W,
                H=H,
                active_intent=active_intent,
                active_object=active_object,
                active_color=active_color,
                track_mode=track_mode,
                is_box_color_fn=_is_box_color,
                pick_focus_object_fn=pick_focus_object,
                ui=ui,
                hand_engine=hand,  # ✅ ensure hand + object separate
            )

        # Tracking + events
        if track_mode != "off":
            run_tracking_pipeline(
                frame=frame,
                dets=dets,
                now=now,
                track_mode=track_mode,
                tracker=tracker,
                eveng=eveng,
                zones=zones,
                recent_events=recent_events,
                identify_mode=identify_mode,
                identifier=identifier,
                ui=ui
            )

        # Heatmap overlay
        frame_for_ui = heat.overlay(frame, strength=0.55) if heatmap_enabled else frame
        shown = draw_ui(frame_for_ui, ui, boxes=boxes, box_label=label, roi=roi)
        cv2.imshow("SightQuery", shown)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()