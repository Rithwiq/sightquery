# app.py
import io
import os
import time
import uuid
from typing import Optional

import cv2
from fastapi import FastAPI, UploadFile, File, Body
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from config import CFG
from query_router import parse_query
from roi import get_named_roi
from ui_overlay import UIState

from ai_detector import AIDetector
from motion_engine import MotionEngine
from heatmap_engine import HeatmapEngine
from ocr_engine import OCREngine
from qr_engine import QREngine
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

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Altnair SightQuery")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Shared processor state
# -------------------------
class Processor:
    def __init__(self):
        self.ui = UIState()
        self.ui.status = "Altnair SightQuery"

        self.active_color = None
        self.active_region = None
        self.active_object = None
        self.active_intent = None

        self.face_mode = False
        self.track_mode = "off"
        self.identify_mode = False
        self.heatmap_enabled = False

        self.last_ocr_ts = 0.0
        self.last_qr_ts = 0.0

        # Engines
        self.ai = AIDetector(model_name="yolov8n.pt", min_interval_s=0.7, conf=0.35)
        self.motion = MotionEngine()
        self.heat = HeatmapEngine(decay=0.97)
        self.ocr = OCREngine()
        self.qr = QREngine()
        self.hand = HandEngine(max_hands=2)

        self.face = FaceEngine(max_faces=4)
        self.emo = EmotionEngine()

        self.tracker = IoUTracker(iou_match=0.25, max_missed=12, trail_len=30)
        self.eveng = EventEngine(loiter_s=8.0, run_speed_px_s=260.0)
        self.zones = None
        self.recent_events = []

        self.identifier = None
        if OpenVocabIdentifier is not None:
            try:
                labels = [
                    "phone","laptop","tablet","keyboard","mouse","monitor","tv",
                    "speaker","microphone","camera","mirror","fire extinguisher",
                    "helmet","safety vest","hard hat","backpack","toolbox",
                    "water puddle","smoke","flame","pipe","valve","cable"
                ]
                self.identifier = OpenVocabIdentifier(labels, min_interval_s=0.8)
            except Exception:
                self.identifier = None

    def _is_box_color(self, frame_bgr, box, color: str, ratio_thresh: float = 0.06) -> bool:
        from fast_color import detect_color_boxes
        x, y, w, h = box
        H, W = frame_bgr.shape[:2]
        x0 = max(0, x); y0 = max(0, y)
        x1 = min(W, x + w); y1 = min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return False

        class _TmpROI:
            def __init__(self, x0, y0, x1, y1):
                self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1

        det = detect_color_boxes(frame_bgr, color, roi=_TmpROI(x0, y0, x1, y1))
        return det.mask_ratio >= ratio_thresh

    def apply_query(self, text: str):
        pq = parse_query(text)
        self.active_color = pq.color
        self.active_region = pq.region
        self.active_object = pq.object_name
        self.active_intent = pq.intent

        # Face toggles
        if pq.intent == "face_track":
            self.face_mode = True
            self.ui.answer = "Face tracking ON."
            return
        if pq.intent == "face_off":
            self.face_mode = False
            self.ui.answer = "Face tracking OFF."
            return

        # Tracking toggles
        if pq.intent == "track_people":
            self.track_mode = "people"
            self.ui.answer = "Tracking ON (people)."
            return
        if pq.intent == "track_objects":
            self.track_mode = "objects"
            self.ui.answer = "Tracking ON (objects)."
            return
        if pq.intent == "track_off":
            self.track_mode = "off"
            self.tracker.tracks.clear()
            self.recent_events.clear()
            self.ui.answer = "Tracking OFF."
            return

        # Identify toggles
        if pq.intent == "identify_on":
            self.identify_mode = True
            self.ui.answer = "Identify ON." if self.identifier else "Identify unavailable."
            return
        if pq.intent == "identify_off":
            self.identify_mode = False
            self.ui.answer = "Identify OFF."
            return

        # Heatmap toggles
        if pq.intent == "heatmap_on":
            self.heatmap_enabled = True
            self.ui.answer = "Heatmap ON."
            return
        if pq.intent == "heatmap_off":
            self.heatmap_enabled = False
            self.ui.answer = "Heatmap OFF."
            return

        # Event status
        if pq.intent == "events_status":
            if not self.recent_events:
                self.ui.answer = "No recent events."
            else:
                tail = self.recent_events[-5:]
                self.ui.answer = "Recent: " + " | ".join([e.message for e in tail])
            return

        # OCR/QR prompts
        if pq.intent == "qr_scan":
            self.ui.answer = "Scanning for QR…"
            return
        if pq.intent == "ocr_read":
            self.ui.answer = "OCR ready. Press ENTER again to read."
            return

        # Generic
        self.ui.answer = "OK."

    def process_frame(self, frame_bgr):
        now = time.time()
        H, W = frame_bgr.shape[:2]
        if self.zones is None:
            self.zones = default_zones(W, H)

        # motion + heat
        _mstats = self.motion.update(frame_bgr)
        if self.heatmap_enabled:
            self.heat.update(frame_bgr)

        roi = get_named_roi(self.active_region, W, H) if self.active_region else None

        # face overlay
        if self.face_mode:
            run_face_pipeline(frame_bgr, self.face, self.emo, self.ui)

        # qr always
        qrs = self.qr.detect(frame_bgr)
        if qrs and self.active_intent == "qr_scan" and (now - self.last_qr_ts > 1.0):
            self.last_qr_ts = now
            self.ui.answer = f"QR: {qrs[0].data[:100]}"

        # ocr on-demand: user must re-submit "ocr"
        # (web UI can send same query again)
        if self.active_intent == "ocr_read" and (now - self.last_ocr_ts > 1.5):
            # optional: only run if user asked recently; kept simple
            pass

        # AI needed if user asked or tracking on
        dets = []
        need_ai = (self.track_mode != "off") or (self.active_intent in (
            "ai_list","ai_count","ai_highlight","focus_center","focus_largest","scene_describe","show_detections"
        ))

        boxes = None
        label = None

        if need_ai:
            dets, boxes, label = run_ai_pipeline(
                ai=self.ai,
                frame=frame_bgr,
                roi=roi,
                W=W,
                H=H,
                active_intent=self.active_intent,
                active_object=self.active_object,
                active_color=self.active_color,
                track_mode=self.track_mode,
                is_box_color_fn=self._is_box_color,
                pick_focus_object_fn=pick_focus_object,
                ui=self.ui,
                hand_engine=self.hand,
            )

        # tracking pipeline
        if self.track_mode != "off":
            run_tracking_pipeline(
                frame=frame_bgr,
                dets=dets,
                now=now,
                track_mode=self.track_mode,
                tracker=self.tracker,
                eveng=self.eveng,
                zones=self.zones,
                recent_events=self.recent_events,
                identify_mode=self.identify_mode,
                identifier=self.identifier,
                ui=self.ui,
            )

        # final overlay heatmap (for web stream)
        out = self.heat.overlay(frame_bgr, strength=0.55) if self.heatmap_enabled else frame_bgr
        return out


PROC = Processor()


def mjpeg_stream(cap: cv2.VideoCapture):
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = PROC.process_frame(frame)

        ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            continue
        buf = jpg.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buf + b"\r\n")


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/query")
def set_query(payload=Body(...)):
    text = (payload.get("text") or "").strip()
    if text:
        PROC.apply_query(text)
        PROC.ui.last_query = text
    return {"ok": True, "answer": PROC.ui.answer}


@app.get("/api/live/stream")
def live_stream():
    cap = cv2.VideoCapture(CFG.cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.frame_height)
    if not cap.isOpened():
        return JSONResponse({"ok": False, "error": "Could not open webcam"}, status_code=500)

    return StreamingResponse(
        mjpeg_stream(cap),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...)):
    vid_id = str(uuid.uuid4())[:8]
    out_path = os.path.join(UPLOAD_DIR, f"{vid_id}_{file.filename}")
    with open(out_path, "wb") as f:
        f.write(await file.read())
    return {"ok": True, "id": vid_id, "path": out_path}


@app.get("/api/video/stream/{vid_id}")
def video_stream(vid_id: str):
    # find matching file
    match = None
    for fn in os.listdir(UPLOAD_DIR):
        if fn.startswith(vid_id + "_"):
            match = os.path.join(UPLOAD_DIR, fn)
            break
    if not match:
        return JSONResponse({"ok": False, "error": "Video not found"}, status_code=404)

    cap = cv2.VideoCapture(match)
    if not cap.isOpened():
        return JSONResponse({"ok": False, "error": f"Could not open video: {match}"}, status_code=500)

    return StreamingResponse(
        mjpeg_stream(cap),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )