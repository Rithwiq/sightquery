# ingest/video_query.py
import json
from collections import Counter

def load_index(index_path: str) -> dict:
    with open(index_path, "r") as f:
        return json.load(f)

def timeline_counts(index: dict, label: str) -> list[dict]:
    out = []
    for ch in index["chunks"]:
        cnt = dict(ch.get("labels", {})).get(label, 0)
        out.append({"start_t": ch["start_t"], "end_t": ch["end_t"], "count": cnt})
    return out

def find_chunks_with(index: dict, label: str, min_count: int = 1) -> list[dict]:
    hits = []
    for ch in index["chunks"]:
        cnt = dict(ch.get("labels", {})).get(label, 0)
        if cnt >= min_count:
            hits.append({"t": ch["start_t"], "count": cnt})
    return hits

def describe_video(index: dict, top_k: int = 12) -> str:
    total = Counter()
    for ch in index["chunks"]:
        total.update(dict(ch.get("labels", {})))

    if not total:
        return "No recognizable objects detected."

    parts = [f"{k}({v})" for k, v in total.most_common(top_k)]
    return "Overall I saw: " + ", ".join(parts)