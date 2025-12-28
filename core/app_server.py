# app_server.py
from __future__ import annotations
import io
import time
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from live_runtime import LiveRuntime
from video_runtime import VideoRuntime

app = FastAPI(title="Altnair SightQuery")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local-only MVP
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

live = LiveRuntime()
video = VideoRuntime()

@app.get("/api/health")
def health():
    return {"ok": True, "ts": time.time()}

# -------- LIVE ----------
@app.post("/api/live/start")
def live_start():
    live.start()
    return {"ok": True}

@app.post("/api/live/stop")
def live_stop():
    live.stop()
    return {"ok": True}

@app.post("/api/live/query")
def live_query(payload: dict):
    q = (payload or {}).get("q", "")
    ans = live.submit_query(q)
    return {"ok": True, "answer": ans}

@app.get("/api/live/state")
def live_state():
    return live.state()

@app.get("/api/live/stream.mjpg")
def live_stream():
    return StreamingResponse(live.mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

# -------- VIDEO ----------
@app.post("/api/video/upload")
async def video_upload(file: UploadFile = File(...)):
    job_id = await video.start_ingest(file)
    return {"ok": True, "job_id": job_id}

@app.get("/api/video/status")
def video_status(job_id: str):
    return video.status(job_id)

@app.post("/api/video/query")
def video_query(payload: dict):
    job_id = (payload or {}).get("job_id", "")
    q = (payload or {}).get("q", "")
    return video.query(job_id, q)