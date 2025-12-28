# events.py
from dataclasses import dataclass
import time
import math

@dataclass
class Event:
    ts: float
    kind: str
    message: str

class EventEngine:
    def __init__(self, loiter_s: float = 8.0, run_speed_px_s: float = 260.0):
        self.loiter_s = loiter_s
        self.run_speed_px_s = run_speed_px_s
        self._entered: dict[tuple[int,str], float] = {}   # (track_id, zone)->ts
        self._active_loiter: set[tuple[int,str]] = set()

    def update(self, tracks, zones: dict[str, object], now: float | None = None) -> list[Event]:
        if now is None:
            now = time.time()
        ev: list[Event] = []

        # crowd metric
        people = [t for t in tracks if t.label == "person"]
        if len(people) >= 4:
            ev.append(Event(now, "crowd", f"Crowd forming: {len(people)} people"))

        for t in tracks:
            cx = t.box[0] + t.box[2]//2
            cy = t.box[1] + t.box[3]//2

            speed = math.hypot(t.vx, t.vy)
            if t.label == "person" and speed > self.run_speed_px_s and t.age > 5:
                ev.append(Event(now, "run", f"Person {t.id} moving fast (speed ~{int(speed)} px/s)"))

            # zone enter/exit + loitering
            for zn, z in zones.items():
                inside = z.contains_point(cx, cy)
                key = (t.id, zn)

                if inside and key not in self._entered:
                    self._entered[key] = now
                    ev.append(Event(now, "zone_enter", f"{t.label} {t.id} entered zone '{zn}'"))

                if (not inside) and key in self._entered:
                    enter_ts = self._entered.pop(key, None)
                    if enter_ts is not None:
                        dwell = now - enter_ts
                        ev.append(Event(now, "zone_exit", f"{t.label} {t.id} exited zone '{zn}' (dwell {dwell:.1f}s)"))
                    self._active_loiter.discard(key)

                if inside and key in self._entered:
                    dwell = now - self._entered[key]
                    if dwell >= self.loiter_s and key not in self._active_loiter:
                        self._active_loiter.add(key)
                        ev.append(Event(now, "loiter", f"{t.label} {t.id} loitering in '{zn}' ({dwell:.1f}s)"))

        return ev