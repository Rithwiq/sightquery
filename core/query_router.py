# query_router.py
import re
from dataclasses import dataclass
from config import SUPPORTED_COLORS

OBJECT_WORDS = [
    "person", "hand",
    "bottle", "cup", "mug", "phone", "laptop", "keyboard", "mouse",
    "book", "remote", "scissors", "banana", "apple", "chair", "tv", "monitor",
    "backpack", "handbag", "knife", "fork", "spoon", "bowl", "plate"
]

@dataclass
class ParsedQuery:
    raw: str
    color: str | None
    intent: str
    region: str | None
    threshold: int | None
    object_name: str | None

def _find_region(raw: str) -> str | None:
    for r in ["left", "right", "top", "bottom", "center", "middle"]:
        if re.search(rf"\b{r}\b", raw):
            return "center" if r == "middle" else r
    return None

def _find_color(raw: str) -> str | None:
    for c in SUPPORTED_COLORS:
        if re.search(rf"\b{re.escape(c)}\b", raw):
            return c
    return None

def _find_object(raw: str) -> str | None:
    for ow in OBJECT_WORDS:
        if re.search(rf"\b{re.escape(ow)}s?\b", raw):
            return ow
    return None

def _extract_threshold(raw: str) -> int | None:
    m = re.search(r"(?:>=|>|over|above|at\s+least)\s*(\d+)", raw)
    if m:
        return int(m.group(1))
    return None

def parse_query(q: str) -> ParsedQuery:
    raw = (q or "").strip().lower()
    region = _find_region(raw)
    color = _find_color(raw)
    obj = _find_object(raw)

    # --- Scene / detections ---
    if any(k in raw for k in ["tell me what you see", "describe scene", "what do you see", "scene summary"]):
        return ParsedQuery(raw, color, "scene_describe", region, None, obj)

    if any(k in raw for k in ["what have you detected", "show detections", "show everything", "draw detections"]):
        return ParsedQuery(raw, color, "show_detections", region, None, obj)

    # --- Face mode ---
    if any(k in raw for k in ["face tracking", "track faces", "analyze faces", "face mode", "faces mode"]):
        return ParsedQuery(raw, color, "face_track", region, None, obj)

    if any(k in raw for k in ["face off", "stop face", "exit face mode", "disable face", "stop faces"]):
        return ParsedQuery(raw, color, "face_off", region, None, obj)

    # --- Tracking toggles ---
    if any(k in raw for k in ["track people", "track persons", "track humans"]):
        return ParsedQuery(raw, color, "track_people", region, None, obj)

    if any(k in raw for k in ["track objects", "track everything", "track all objects"]):
        return ParsedQuery(raw, color, "track_objects", region, None, obj)

    if any(k in raw for k in ["track off", "stop tracking", "tracking off"]):
        return ParsedQuery(raw, color, "track_off", region, None, obj)

    # --- Identify toggles ---
    if any(k in raw for k in ["identify on", "id on", "open vocab on"]):
        return ParsedQuery(raw, color, "identify_on", region, None, obj)

    if any(k in raw for k in ["identify off", "id off", "open vocab off"]):
        return ParsedQuery(raw, color, "identify_off", region, None, obj)

    # --- Events status ---
    if any(k in raw for k in ["events", "event status", "what events", "recent events"]):
        return ParsedQuery(raw, color, "events_status", region, None, obj)

    # --- toggles / modes ---
    if any(k in raw for k in ["heatmap on", "enable heatmap", "show heatmap"]):
        return ParsedQuery(raw, color, "heatmap_on", region, None, obj)
    if any(k in raw for k in ["heatmap off", "disable heatmap", "hide heatmap"]):
        return ParsedQuery(raw, color, "heatmap_off", region, None, obj)

    if any(k in raw for k in ["motion status", "activity status", "is it moving", "movement status"]):
        return ParsedQuery(raw, color, "motion_status", region, None, obj)

    if any(k in raw for k in ["scan qr", "qr scan", "read qr", "qr code"]):
        return ParsedQuery(raw, color, "qr_scan", region, None, obj)

    if any(k in raw for k in ["read text", "ocr", "read what this says", "what does this say", "warning label text"]):
        return ParsedQuery(raw, color, "ocr_read", region, None, obj)

    if any(k in raw for k in ["focus object", "focus center", "closest to center"]):
        return ParsedQuery(raw, color, "focus_center", region, None, obj)
    if any(k in raw for k in ["largest object", "most prominent"]):
        return ParsedQuery(raw, color, "focus_largest", region, None, obj)

    # --- RULES ---
    if raw.startswith("rule clear") or raw == "clear rules":
        return ParsedQuery(raw, None, "rule_clear", region, None, None)

    if any(k in raw for k in ["alert me if", "notify when", "rule add", "watch for"]):
        threshold = _extract_threshold(raw)
        return ParsedQuery(raw, color, "rule_add", region, threshold, None)

    # --- AI object queries ---
    if any(k in raw for k in ["what objects", "what object", "identify objects", "name the objects"]):
        return ParsedQuery(raw, color, "ai_list", region, None, obj)

    if ("how many" in raw or "count" in raw or "number of" in raw) and obj:
        return ParsedQuery(raw, color, "ai_count", region, None, obj)

    if any(k in raw for k in ["show", "highlight", "find", "detect", "mark"]) and obj:
        return ParsedQuery(raw, color, "ai_highlight", region, None, obj)

    # --- Fast color intents ---
    if any(phrase in raw for phrase in ["how many", "count", "number of"]):
        intent = "count"
    elif any(phrase in raw for phrase in ["is there", "anything", "present", "do you see", "visible"]):
        intent = "presence"
    elif any(phrase in raw for phrase in ["highlight", "show", "find", "detect", "mark"]):
        intent = "highlight"
    else:
        intent = "unknown"

    return ParsedQuery(raw, color, intent, region, None, None)