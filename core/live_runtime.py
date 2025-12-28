# live_runtime.py
from __future__ import annotations
import cv2, time, threading
from dataclasses import dataclass
from typing import Optional
import numpy as np

from config import CFG
from query_router import parse_query

# your existing engines
from ai_detector import AIDetector
from motion_engine import MotionEngine
from heatmap_engine import HeatmapEngine
from ocr_engine import OCREngine
from qr_engine import QREngine
from hand_engine import HandEngine
from face_engine import FaceEngine
from emotion_engine import EmotionEngine

from pipelines_ai import run_ai_pipeline
from pipelines_face import run_face_pipeline
from pipelines_track import run_tracking_pipeline
from spatial import pick_focus_object
from roi import get_named_roi
from fast_color import detect_color_boxes

@dataclass
class LiveState:
    running: bool = False
    answer: str = ""
    last_query: str = ""
    mode: str = "live"
    fps: float = 0.0

class LiveRuntime:
    def __init__(self):
        self.state_ = LiveState()
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.stop_flag = False

        self.frame_bgr: Optional[np.ndarray] = None
        self.last_jpeg: Optional[bytes] = None

        # engines
        self.ai = AIDetector(model_name="yolov8n.pt", min_interval_s=0.25, conf=0.35)
        self.motion = MotionEngine()
        self.heat = HeatmapEngine(decay=0.97)
        self.ocr = OCREngine()
        self.qr = QREngine()
        self.hand = HandEngine(max_hands=2)
        self.face = FaceEngine(max_faces=4)
        self.emo = EmotionEngine()

        # modes
        self.face_mode = False
        self.track_mode = "off"
        self.heatmap_enabled = False

        # query-derived
        self.active_intent = None
        self.active_color = None
        self.active_region = None
        self.active_object = None

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_flag = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        with self.lock:
            self.state_.running = True

    def stop(self):
        self.stop_flag = True
        with self.lock:
            self.state_.running = False

    def state(self):
        with self.lock:
            return self.state_.__dict__.copy()

    def submit_query(self, q: str) -> str:
        pq = parse_query(q)
        with self.lock:
            self.state_.last_query = q
            self.active_intent = pq.intent
            self.active_color = pq.color
            self.active_region = pq.region
            self.active_object = pq.object_name

            # toggle examples
            if pq.intent == "face_track":
                self.face_mode = True
                self.state_.answer = "Face tracking ON."
            elif pq.intent == "face_off":
                self.face_mode = False
                self.state_.answer = "Face tracking OFF."
            elif pq.intent == "heatmap_on":
                self.heatmap_enabled = True
                self.state_.answer = "Heatmap ON."
            elif pq.intent == "heatmap_off":
                self.heatmap_enabled = False
                self.state_.answer = "Heatmap OFF."
            else:
                self.state_.answer = "OK."

            return self.state_.answer

    def mjpeg_generator(self):
        while True:
            if self.stop_flag:
                time.sleep(0.1)
                continue
            b = self.last_jpeg
            if not b:
                time.sleep(0.01)
                continue
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + b + b"\r\n")

    def _loop(self):
        cap = cv2.VideoCapture(CFG.cam_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.frame_height)

        t0 = time.time()
        frames = 0

        while not self.stop_flag:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue

            now = time.time()
            frames += 1
            if now - t0 > 1.0:
                fps = frames / (now - t0)
                t0 = now
                frames = 0
                with self.lock:
                    self.state_.fps = fps

            H, W = frame.shape[:2]
            roi = get_named_roi(self.active_region, W, H) if self.active_region else None

            # optional face overlay
            if self.face_mode:
                # (this pipeline draws on frame)
                run_face_pipeline(frame, self.face, self.emo, ui=None)  # update pipeline to allow ui=None

            # run AI pipeline when asked
            need_ai = self.active_intent in ("scene_describe", "show_detections", "ai_list", "ai_count", "ai_highlight")
            if need_ai:
                # you already have this pipeline; it draws/popups via ui in desktop mode.
                # Here, we just draw boxes/shading and set answer.
                dets, _boxes, _label = run_ai_pipeline(
                    ai=self.ai,
                    frame=frame,
                    roi=roi,
                    W=W, H=H,
                    active_intent=self.active_intent,
                    active_object=self.active_object,
                    active_color=self.active_color,
                    track_mode="off",
                    is_box_color_fn=self._is_box_color,
                    pick_focus_object_fn=pick_focus_object,
                    ui=self  # cheat: reuse state setter in pipeline, or refactor pipeline to return text
                )
                with self.lock:
                    # basic “tell me what you see”
                    if self.active_intent == "scene_describe":
                        self.state_.answer = "Scene summary updated."
                    elif self.active_intent == "show_detections":
                        self.state_.answer = f"Detections: {len(dets)}"

            # heat overlay
            if self.heatmap_enabled:
                self.heat.update(frame)
                frame = self.heat.overlay(frame, strength=0.55)

            # encode jpeg for browser stream
            ok2, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok2:
                self.last_jpeg = jpg.tobytes()

        cap.release()

    def _is_box_color(self, frame_bgr, box, color: str, ratio_thresh: float = 0.06) -> bool:
        x, y, w, h = box
        H, W = frame_bgr.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return False

        class _TmpROI:
            def __init__(self, x0, y0, x1, y1):
                self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1

        det = detect_color_boxes(frame_bgr, color, roi=_TmpROI(x0, y0, x1, y1))
        return det.mask_ratio >= ratio_thresh