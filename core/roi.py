# roi.py
from dataclasses import dataclass

@dataclass(frozen=True)
class ROI:
    name: str
    x0: int
    y0: int
    x1: int
    y1: int

    def clamp(self, w: int, h: int) -> "ROI":
        return ROI(
            self.name,
            max(0, min(self.x0, w-1)),
            max(0, min(self.y0, h-1)),
            max(0, min(self.x1, w)),
            max(0, min(self.y1, h)),
        )

def get_named_roi(name: str | None, w: int, h: int) -> ROI | None:
    if not name:
        return None

    name = name.lower().strip()

    if name in ("left", "left side"):
        return ROI("left", 0, 0, w // 2, h).clamp(w, h)
    if name in ("right", "right side"):
        return ROI("right", w // 2, 0, w, h).clamp(w, h)
    if name in ("top", "top half"):
        return ROI("top", 0, 0, w, h // 2).clamp(w, h)
    if name in ("bottom", "bottom half"):
        return ROI("bottom", 0, h // 2, w, h).clamp(w, h)
    if name in ("center", "middle"):
        cx0, cy0 = w // 4, h // 4
        cx1, cy1 = 3 * w // 4, 3 * h // 4
        return ROI("center", cx0, cy0, cx1, cy1).clamp(w, h)

    return None