# SightQuery

SightQuery is a lightweight, privacy-first visual search interface that allows users to ask real-time questions about a live camera feed.

The system uses deterministic computer vision for fast, frame-by-frame inference (e.g. color presence and counting), with a design that supports optional AI-based semantic inference on demand.

## Features
- Live webcam feed with query-driven interaction
- Real-time color detection and counting
- Dynamic bounding boxes that update per frame
- Zero data storage, fully local processing
- Modular architecture for AI + non-AI inference

## Example Queries
- "is there anything yellow"
- "how many blue"
- "highlight red"

## Tech Stack
- Python
- OpenCV
- NumPy

## Privacy
SightQuery does not store, transmit, or log camera data. All inference is performed locally and transiently in memory.