# tracker.py
from dataclasses import dataclass, field
import time
import math

@dataclass
class Track:
    id: int
    label: str
    box: tuple[int, int, int, int]  # x,y,w,h
    conf: float
    last_ts: float
    age: int = 1
    missed: int = 0
    vx: float = 0.0   # px/s
    vy: float = 0.0
    trail: list[tuple[int,int]] = field(default_factory=list)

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

def _center(box):
    x,y,w,h = box
    return (x + w//2, y + h//2)

class IoUTracker:
    def __init__(self, iou_match: float = 0.25, max_missed: int = 10, trail_len: int = 25):
        self.iou_match = iou_match
        self.max_missed = max_missed
        self.trail_len = trail_len
        self._next_id = 1
        self.tracks: dict[int, Track] = {}

    def update(self, dets: list[dict], now: float | None = None) -> list[Track]:
        """
        dets: [{label:str, conf:float, box:(x,y,w,h)}, ...]
        """
        if now is None:
            now = time.time()

        # mark all as unmatched
        used_tracks = set()
        assigned = {}

        # greedy match by IoU (good enough for MVP)
        for d in dets:
            best_id = None
            best_i = 0.0
            for tid, t in self.tracks.items():
                if tid in used_tracks:
                    continue
                if t.label != d["label"]:
                    continue
                i = _iou(t.box, d["box"])
                if i > best_i:
                    best_i = i
                    best_id = tid

            if best_id is not None and best_i >= self.iou_match:
                assigned[best_id] = d
                used_tracks.add(best_id)
            else:
                tid = self._next_id
                self._next_id += 1
                # create new
                tr = Track(
                    id=tid,
                    label=d["label"],
                    box=d["box"],
                    conf=float(d["conf"]),
                    last_ts=now,
                )
                c = _center(tr.box)
                tr.trail = [c]
                self.tracks[tid] = tr
                used_tracks.add(tid)

        # update matched
        for tid, d in assigned.items():
            t = self.tracks[tid]
            prev_c = _center(t.box)
            new_c = _center(d["box"])
            dt = max(1e-3, now - t.last_ts)
            t.vx = (new_c[0] - prev_c[0]) / dt
            t.vy = (new_c[1] - prev_c[1]) / dt
            t.box = d["box"]
            t.conf = float(d["conf"])
            t.last_ts = now
            t.age += 1
            t.missed = 0
            t.trail.append(new_c)
            if len(t.trail) > self.trail_len:
                t.trail = t.trail[-self.trail_len:]

        # increment missed for unmatched
        for tid, t in list(self.tracks.items()):
            if tid in used_tracks:
                continue
            t.missed += 1
            if t.missed > self.max_missed:
                self.tracks.pop(tid, None)

        return list(self.tracks.values())