# ingest/video_ingest.py
import os, json, math
import cv2
from dataclasses import dataclass
from collections import Counter

@dataclass
class IngestConfig:
    chunk_s: float = 2.0          # chunk length in seconds
    sample_fps: float = 2.0       # how many frames per second to analyze
    save_keyframes: bool = True
    keyframe_each_chunk: bool = True
    max_dets_per_frame: int = 50

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _sec_to_name(t: float) -> str:
    return f"t_{t:09.1f}".replace(".", "_")

def ingest_video(
    video_path: str,
    out_dir: str,
    *,
    ai,                   # your AIDetector instance
    hand_engine=None,     # optional HandEngine
    ocr_engine=None,      # optional OCREngine
    qr_engine=None,       # optional QREngine
    cfg: IngestConfig = IngestConfig(),
):
    _ensure_dir(out_dir)
    kf_dir = os.path.join(out_dir, "keyframes")
    if cfg.save_keyframes:
        _ensure_dir(kf_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = (total_frames / fps) if total_frames else None

    step = max(1, int(round(fps / cfg.sample_fps)))  # analyze every N frames
    chunk_frames = max(1, int(round(cfg.chunk_s * fps)))

    index = {
        "video_path": video_path,
        "fps": fps,
        "total_frames": total_frames,
        "duration_s": duration_s,
        "chunk_s": cfg.chunk_s,
        "sample_fps": cfg.sample_fps,
        "chunks": []
    }

    frame_i = 0
    chunk_id = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # only analyze sampled frames
        if frame_i % step != 0:
            frame_i += 1
            continue

        t = frame_i / fps
        # chunk boundaries
        cur_chunk_id = int(frame_i // chunk_frames)

        # start new chunk
        if cur_chunk_id != chunk_id and len(index["chunks"]) > 0:
            chunk_id = cur_chunk_id

        # ensure chunk exists
        while len(index["chunks"]) <= cur_chunk_id:
            start_t = len(index["chunks"]) * cfg.chunk_s
            index["chunks"].append({
                "chunk_id": len(index["chunks"]),
                "start_t": start_t,
                "end_t": start_t + cfg.chunk_s,
                "frames": 0,
                "labels": {},
                "hands": 0,
                "qr": [],
                "ocr": [],
            })

        ch = index["chunks"][cur_chunk_id]
        ch["frames"] += 1

        # YOLO detections
        dets, _ = ai.detect(frame, roi=None, force=True)  # force=True for offline batch
        dets = dets[: cfg.max_dets_per_frame]
        labels = [d.label for d in dets]
        c = Counter(labels)
        for k, v in c.items():
            ch["labels"][k] = ch["labels"].get(k, 0) + int(v)

        # Hand detections (optional)
        if hand_engine is not None:
            hands = hand_engine.detect(frame)  # you define return type in hand_engine.py
            if hands:
                ch["hands"] += len(hands)

        # QR (optional)
        if qr_engine is not None:
            qrs = qr_engine.detect(frame)
            if qrs:
                for q in qrs[:2]:
                    ch["qr"].append({"t": t, "data": (q.data or "")[:120]})

        # OCR (optional, expensive)
        if ocr_engine is not None and (ch["frames"] % 3 == 0):
            txt = ocr_engine.read(frame)
            if txt:
                ch["ocr"].append({"t": t, "text": txt[:200]})

        # Save keyframe each chunk (first sampled frame in chunk)
        if cfg.save_keyframes and cfg.keyframe_each_chunk and ch["frames"] == 1:
            name = _sec_to_name(t) + ".jpg"
            cv2.imwrite(os.path.join(kf_dir, name), frame)

        frame_i += 1

    cap.release()

    # Normalize: convert totals to "per chunk" summary
    for ch in index["chunks"]:
        # keep only top labels
        ch["top_labels"] = sorted(ch["labels"].items(), key=lambda x: -x[1])[:15]

    # write index.json
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=2)

    return index