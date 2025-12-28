from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
from ingest.video_ingest import ingest_video

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    path = f"outputs/{file.filename}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    ingest_video(path)
    return {"status": "processed", "file": file.filename}