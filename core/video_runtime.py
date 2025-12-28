# video_runtime.py
from __future__ import annotations
import os, uuid, shutil
from dataclasses import dataclass
from typing import Dict, Any
from fastapi import UploadFile

from ingest.video_ingest import ingest_video, IngestConfig
from ingest.video_query import query_index, describe_video
from ai_detector import AIDetector

@dataclass
class Job:
    status: str = "queued"   # queued | running | done | error
    error: str = ""
    out_dir: str = ""
    index: dict | None = None

class VideoRuntime:
    def __init__(self):
        self.jobs: Dict[str, Job] = {}
        self.ai = AIDetector(model_name="yolov8n.pt", min_interval_s=0.0, conf=0.35)

    async def start_ingest(self, file: UploadFile) -> str:
        job_id = uuid.uuid4().hex[:10]
        out_dir = os.path.join("outputs", f"video_{job_id}")
        os.makedirs(out_dir, exist_ok=True)

        tmp_path = os.path.join(out_dir, file.filename)
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        self.jobs[job_id] = Job(status="running", out_dir=out_dir)

        try:
            index = ingest_video(
                video_path=tmp_path,
                out_dir=out_dir,
                ai=self.ai,
                hand_engine=None,
                ocr_engine=None,
                qr_engine=None,
                cfg=IngestConfig(chunk_s=2.0, sample_fps=2.0, save_keyframes=True),
            )
            self.jobs[job_id].index = index
            self.jobs[job_id].status = "done"
        except Exception as e:
            self.jobs[job_id].status = "error"
            self.jobs[job_id].error = str(e)

        return job_id

    def status(self, job_id: str) -> Dict[str, Any]:
        j = self.jobs.get(job_id)
        if not j:
            return {"ok": False, "error": "unknown job_id"}
        return {"ok": True, "status": j.status, "error": j.error, "out_dir": j.out_dir}

    def query(self, job_id: str, q: str):
        j = self.jobs.get(job_id)
        if not j or not j.index:
            return {"ok": False, "error": "job not ready"}
        ans = query_index(j.index, q)
        return {"ok": True, "answer": ans}

    def describe(self, job_id: str):
        j = self.jobs.get(job_id)
        if not j or not j.index:
            return {"ok": False, "error": "job not ready"}
        return {"ok": True, "summary": describe_video(j.index, top_k=12)}