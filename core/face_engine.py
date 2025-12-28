# face_engine.py
from dataclasses import dataclass
import time
import math
import numpy as np
import cv2

import mediapipe as mp

@dataclass
class FacePerson:
    person_id: int
    box: tuple[int, int, int, int]     # x,y,w,h
    yaw: float                         # degrees (rough)
    pitch: float                       # degrees (rough)
    roll: float                        # degrees (rough)
    looking: bool
    blink: bool
    eye_open: float                    # 0..1 proxy
    updated_ts: float

def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter + 1e-6
    return inter / union

def _dist(p, q) -> float:
    return math.hypot(p[0]-q[0], p[1]-q[1])

def _eye_aspect_ratio(pts):
    # pts: list of 6 (x,y) around the eye
    # EAR = (||p2-p6|| + ||p3-p5||) / (2||p1-p4||)
    p1,p2,p3,p4,p5,p6 = pts
    return (_dist(p2,p6) + _dist(p3,p5)) / (2.0 * _dist(p1,p4) + 1e-6)

class FaceEngine:
    """
    Multi-face IDs + head pose proxy + blink proxy using MediaPipe Face Mesh.
    """
    def __init__(self, max_faces: int = 4, iou_match: float = 0.25):
        self.max_faces = max_faces
        self.iou_match = iou_match
        self._next_id = 1
        self._tracks: dict[int, tuple[int,int,int,int]] = {}  # id -> last box
        self._last_seen: dict[int, float] = {}
        self._blink_state: dict[int, bool] = {}

        self.mp_face_mesh = mp.solutions.face_mesh
        self.mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            refine_landmarks=True,  # iris landmarks included
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Eye landmark indices (MediaPipe FaceMesh)
        # Left eye: 33..133 region; using classic 6-point EAR approximation
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

        # Pose proxy points (nose tip, left/right cheek, chin, forehead-ish)
        self.NOSE_TIP = 1
        self.LEFT_CHEEK = 234
        self.RIGHT_CHEEK = 454
        self.CHIN = 152
        self.FOREHEAD = 10

    def _assign_ids(self, boxes):
        now = time.time()
        assigned = {}
        used_tracks = set()

        for b in boxes:
            best_id = None
            best_iou = 0.0
            for tid, tb in self._tracks.items():
                if tid in used_tracks:
                    continue
                score = _iou(b, tb)
                if score > best_iou:
                    best_iou = score
                    best_id = tid

            if best_id is not None and best_iou >= self.iou_match:
                assigned[best_id] = b
                used_tracks.add(best_id)
            else:
                tid = self._next_id
                self._next_id += 1
                assigned[tid] = b
                used_tracks.add(tid)

        # update tracks
        for tid, b in assigned.items():
            self._tracks[tid] = b
            self._last_seen[tid] = now

        # prune old tracks
        for tid in list(self._tracks.keys()):
            if now - self._last_seen.get(tid, 0) > 2.0:
                self._tracks.pop(tid, None)
                self._last_seen.pop(tid, None)
                self._blink_state.pop(tid, None)

        return assigned

    def analyze(self, frame_bgr) -> list[FacePerson]:
        H, W = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            return []

        # boxes + landmarks per face
        boxes = []
        faces_lm = []
        for lm in res.multi_face_landmarks[: self.max_faces]:
            pts = [(int(p.x * W), int(p.y * H)) for p in lm.landmark]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, y0, x1, y1 = max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(H, max(ys))
            boxes.append((x0, y0, max(1, x1 - x0), max(1, y1 - y0)))
            faces_lm.append(pts)

        id_map = self._assign_ids(boxes)
        # align ids back to landmarks by matching box
        out: list[FacePerson] = []
        now = time.time()

        for tid, box in id_map.items():
            # find matching landmarks set
            idx = None
            for i, b in enumerate(boxes):
                if _iou(box, b) > 0.9:
                    idx = i
                    break
            if idx is None:
                # fallback: best IoU
                idx = max(range(len(boxes)), key=lambda i: _iou(box, boxes[i]))

            pts = faces_lm[idx]

            # --- Blink / eye openness proxy ---
            le = [pts[i] for i in self.LEFT_EYE]
            re = [pts[i] for i in self.RIGHT_EYE]
            ear = (_eye_aspect_ratio(le) + _eye_aspect_ratio(re)) / 2.0

            # heuristic thresholds (tune if needed)
            blink_now = ear < 0.20
            prev = self._blink_state.get(tid, False)
            blink_event = blink_now and not prev
            self._blink_state[tid] = blink_now

            # eye_open scaled 0..1 (rough)
            eye_open = max(0.0, min(1.0, (ear - 0.18) / (0.30 - 0.18)))

            # --- Head pose proxy (rough, but useful) ---
            # We’ll estimate yaw/pitch/roll from landmark geometry (not perfect, but stable).
            nose = pts[self.NOSE_TIP]
            lch = pts[self.LEFT_CHEEK]
            rch = pts[self.RIGHT_CHEEK]
            chin = pts[self.CHIN]
            fore = pts[self.FOREHEAD]

            # roll from eye-line / cheek-line slope
            roll = math.degrees(math.atan2(rch[1] - lch[1], rch[0] - lch[0]))

            # yaw from nose position between cheeks (- left, + right)
            midx = (lch[0] + rch[0]) / 2.0
            half = max(1.0, (rch[0] - lch[0]) / 2.0)
            yaw = ((nose[0] - midx) / half) * 35.0  # scaled degrees

            # pitch from nose between forehead/chin
            midy = (fore[1] + chin[1]) / 2.0
            halfy = max(1.0, (chin[1] - fore[1]) / 2.0)
            pitch = ((nose[1] - midy) / halfy) * 25.0  # scaled degrees

            looking = abs(yaw) < 12 and abs(pitch) < 10

            out.append(FacePerson(
                person_id=tid,
                box=box,
                yaw=float(yaw),
                pitch=float(pitch),
                roll=float(roll),
                looking=bool(looking),
                blink=bool(blink_event),
                eye_open=float(eye_open),
                updated_ts=now
            ))

        out.sort(key=lambda p: p.person_id)
        return out