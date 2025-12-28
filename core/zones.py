# zones.py
from dataclasses import dataclass

@dataclass
class Zone:
    name: str
    x0: int
    y0: int
    x1: int
    y1: int

    def contains_point(self, x: int, y: int) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

def default_zones(W: int, H: int) -> dict[str, Zone]:
    # simple defaults; you can later add a UI to draw zones
    return {
        "lz": Zone("lz", int(W*0.25), int(H*0.55), int(W*0.75), int(H*0.95)),
        "left": Zone("left", 0, 0, int(W*0.33), H),
        "right": Zone("right", int(W*0.66), 0, W, H),
        "center": Zone("center", int(W*0.33), 0, int(W*0.66), H),
    }