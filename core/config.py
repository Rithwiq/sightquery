# config.py
from dataclasses import dataclass

@dataclass(frozen=True)
class AppConfig:
    cam_index: int = 0
    frame_width: int = 960
    frame_height: int = 540

    # UI
    bar_height: int = 90
    padding: int = 16

    # Detection
    min_contour_area: int = 900      # increase if you get too many small boxes
    max_contour_area: int = 250000   # ignore absurdly large blobs
    morph_kernel: int = 7            # odd number
    morph_iters: int = 2

CFG = AppConfig()

# HSV color ranges (OpenCV HSV: H=0..179)
# These are practical starting points; lighting changes matter.
HSV_RANGES = {
    "yellow": ((18, 70, 70), (35, 255, 255)),
    "orange": ((8, 90, 90), (18, 255, 255)),
    "green":  ((36, 60, 60), (85, 255, 255)),
    "blue":   ((90, 60, 60), (130, 255, 255)),
    # Red wraps around hue 0/179, so handled separately in fast_color.py
    "red":    None,
}

SUPPORTED_COLORS = ["yellow", "orange", "red", "green", "blue"]