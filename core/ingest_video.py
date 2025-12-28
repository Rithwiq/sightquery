# ingest_video.py
import os
from ai_detector import AIDetector
from ingest.video_ingest import ingest_video, IngestConfig

def main():
    video_path = "myvideo.mp4"
    out_dir = os.path.join("outputs", "myvideo")

    ai = AIDetector(model_name="yolov8n.pt", min_interval_s=0.0, conf=0.35)

    ingest_video(
        video_path,
        out_dir,
        ai=ai,
        hand_engine=None,
        ocr_engine=None,
        qr_engine=None,
        cfg=IngestConfig(chunk_s=2.0, sample_fps=2.0)
    )

    print("Done. Check:", out_dir)

if __name__ == "__main__":
    main()