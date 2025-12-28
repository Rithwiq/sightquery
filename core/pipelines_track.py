# pipelines_track.py
import cv2
from ui_overlay import set_alert


def _draw_trail(frame, trail):
    if not trail or len(trail) < 2:
        return
    for i in range(1, len(trail)):
        cv2.line(frame, trail[i - 1], trail[i], (255, 255, 255), 2)


def _draw_zone_overlays(frame, zones_dict):
    for name, z in zones_dict.items():
        cv2.rectangle(frame, (z.x0, z.y0), (z.x1, z.y1), (80, 80, 80), 2)
        cv2.putText(frame, name, (z.x0 + 6, z.y0 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 2)


def run_tracking_pipeline(
    *,
    frame,
    dets,
    now,
    track_mode,
    tracker,
    eveng,
    zones,
    recent_events,
    identify_mode,
    identifier,
    ui
):
    """
    Returns:
      tracks
    """
    if track_mode == "off":
        return []

    if zones is not None:
        _draw_zone_overlays(frame, zones)

    # IMPORTANT: in people mode, only real people count as people.
    # Hands (relabelled) will not enter this list.
    if track_mode == "people":
        dets_t = [d for d in dets if d.label == "person"]
    else:
        dets_t = dets

    tdets = [{"label": d.label, "conf": float(d.conf), "box": d.box} for d in dets_t]
    tracks = tracker.update(tdets, now=now)

    # events
    evs = eveng.update(tracks, zones, now=now)
    for e in evs:
        recent_events.append(e)
        recent_events[:] = recent_events[-30:]
        set_alert(ui, e.message, seconds=1.2)

    # overlay tracks + trails + optional open-vocab identify
    H, W = frame.shape[:2]
    for t in tracks:
        x, y, w, h = t.box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
        _draw_trail(frame, t.trail)

        spd = int((t.vx * t.vx + t.vy * t.vy) ** 0.5)
        cv2.putText(frame, f"{t.label} {t.id} v~{spd}", (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        if identify_mode and identifier is not None and identifier.available():
            crop = frame[y:y+h, x:x+w]
            if crop.size:
                r = identifier.identify(crop)
                if r and r.score >= 0.30:
                    cv2.putText(frame, f"ID: {r.name} ({int(r.score*100)}%)", (x, min(H - 10, y + h + 18)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    ppl = sum(1 for t in tracks if t.label == "person")
    if track_mode == "people":
        ui.answer = f"Tracking people: {ppl} | Events: {len(recent_events)}"
    else:
        ui.answer = f"Tracking objects: {len(tracks)} | People: {ppl} | Events: {len(recent_events)}"

    return tracks