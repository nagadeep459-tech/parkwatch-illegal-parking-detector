"""
Illegal Parking Detection — FastAPI Backend
Flipkart Gridlock Hackathon 2.0

Endpoints:
  POST /detect/video    — upload video, get back violation events + annotated frames (MJPEG stream)
  GET  /violations      — list all logged violations
  GET  /stats           — summary stats for dashboard
  GET  /health          — health check
"""

from __future__ import annotations

import io
import os
import time
import uuid
import json
import base64
import threading
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Generator

import cv2
import numpy as np
import easyocr
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from ultralytics import YOLO
import supervision as sv

# ── Config ────────────────────────────────────────────────────────────────────
WEIGHTS_PATH  = Path(os.getenv("WEIGHTS_PATH", "weights/best.pt"))
CONF_THRESH = float(os.getenv("CONF_THRESH", "0.10"))
MAX_FRAMES    = int(os.getenv("MAX_FRAMES", "300"))   # cap video length for demo
FRAME_SKIP    = int(os.getenv("FRAME_SKIP", "2"))     # process every Nth frame

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Parking Violation Detection API",
    description="YOLOv8-based illegal parking detection with OCR license plate extraction.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Globals (lazy-loaded) ─────────────────────────────────────────────────────
_model:  YOLO | None = None
_reader: easyocr.Reader | None = None
_lock = threading.Lock()

# In-memory violation log  {session_id: [ViolationRecord]}
violation_log: dict[str, list[dict]] = defaultdict(list)


def get_model() -> YOLO:
    global _model
    if _model is None:
        if not WEIGHTS_PATH.exists():
            raise RuntimeError(
                f"Weights not found at {WEIGHTS_PATH}. "
                "Run the Colab notebook first and place best.pt in weights/."
            )
        _model = YOLO(str(WEIGHTS_PATH))
    return _model


def get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_plate(frame: np.ndarray, box: list[float]) -> str:
    """Crop the detected region and run EasyOCR on it."""
    x1, y1, x2, y2 = map(int, box)
    # Expand crop slightly for better OCR
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1 - 8), max(0, y1 - 8)
    x2, y2 = min(w, x2 + 8), min(h, y2 + 8)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return "UNKNOWN"
    reader = get_reader()
    results = reader.readtext(crop, detail=0, paragraph=False)
    plate = " ".join(results).strip().upper()
    return plate if plate else "UNKNOWN"


def annotate_frame(frame: np.ndarray, detections: sv.Detections, labels: list[str]) -> np.ndarray:
    """Draw bounding boxes + violation overlay on frame."""
    frame = frame.copy()

    box_annotator = sv.BoxAnnotator(
        color=sv.ColorPalette.from_hex(["#FF3B30"]),
        thickness=2,
    )
    label_annotator = sv.LabelAnnotator(
        color=sv.ColorPalette.from_hex(["#FF3B30"]),
        text_color=sv.Color.WHITE,
        text_scale=0.5,
        text_thickness=1,
    )

    frame = box_annotator.annotate(scene=frame, detections=detections)
    frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)

    # Violation count watermark
    cv2.putText(
        frame,
        f"VIOLATIONS: {len(detections)}",
        (12, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    cv2.putText(frame, ts, (12, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    return frame


def frame_to_jpeg_b64(frame: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


def process_video(
    video_bytes: bytes,
    session_id: str,
) -> Generator[str, None, None]:
    """
    Process video frame-by-frame.
    Yields newline-delimited JSON (NDJSON) — each line is one frame event.
    """
    model = get_model()

    # Write temp file
    tmp_path = Path(f"/tmp/{session_id}.mp4")
    tmp_path.write_bytes(video_bytes)

    cap = cv2.VideoCapture(str(tmp_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0
    processed = 0

    try:
        while cap.isOpened() and processed < MAX_FRAMES:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % FRAME_SKIP != 0:
                continue
            processed += 1

            result = model(frame, conf=CONF_THRESH, verbose=False)[0]
            dets = sv.Detections.from_ultralytics(result)

            violations = []
            for i, (box, conf, cls_id) in enumerate(
                zip(dets.xyxy, dets.confidence, dets.class_id)
            ):
                plate = extract_plate(frame, box.tolist())
                v = {
                    "id": str(uuid.uuid4()),
                    "session_id": session_id,
                    "frame": frame_idx,
                    "timestamp_sec": round(frame_idx / fps, 2),
                    "class": result.names[int(cls_id)],
                    "confidence": round(float(conf), 3),
                    "bbox": [round(float(x), 1) for x in box.tolist()],
                    "plate": plate,
                    "detected_at": datetime.utcnow().isoformat(),
                }
                violations.append(v)
                violation_log[session_id].append(v)

            labels = [
                f"{v['class']} {v['confidence']:.2f} | {v['plate']}"
                for v in violations
            ]
            ann_frame = annotate_frame(frame, dets, labels)
            frame_b64 = frame_to_jpeg_b64(ann_frame)

            event = {
                "type": "frame",
                "session_id": session_id,
                "frame_idx": frame_idx,
                "total_frames": total_frames,
                "progress": round(frame_idx / max(total_frames, 1) * 100, 1),
                "violation_count": len(violations),
                "violations": violations,
                "annotated_frame": frame_b64,
            }
            yield json.dumps(event) + "\n"

        # Final summary event
        all_violations = violation_log[session_id]
        summary = {
            "type": "summary",
            "session_id": session_id,
            "total_violations": len(all_violations),
            "frames_processed": processed,
            "unique_plates": list({v["plate"] for v in all_violations if v["plate"] != "UNKNOWN"}),
            "violation_classes": list({v["class"] for v in all_violations}),
        }
        yield json.dumps(summary) + "\n"

    finally:
        cap.release()
        tmp_path.unlink(missing_ok=True)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "weights_loaded": WEIGHTS_PATH.exists()}


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    """
    Upload a traffic video. Returns NDJSON stream of frame events.
    Each JSON line contains: frame_idx, violations[], annotated_frame (base64 JPEG).
    Final line is type=summary.
    """
    if not file.content_type.startswith("video/"):
        raise HTTPException(400, "Only video files are accepted.")

    session_id = str(uuid.uuid4())
    video_bytes = await file.read()

    return StreamingResponse(
        process_video(video_bytes, session_id),
        media_type="application/x-ndjson",
        headers={"X-Session-Id": session_id},
    )


@app.get("/violations")
def get_violations(session_id: str | None = None):
    """Return logged violations, optionally filtered by session."""
    if session_id:
        return violation_log.get(session_id, [])
    # Flatten all sessions
    all_v = []
    for vlist in violation_log.values():
        all_v.extend(vlist)
    return all_v


@app.get("/stats")
def get_stats(session_id: str | None = None):
    """Return aggregated stats for the dashboard."""
    violations = (
        violation_log.get(session_id, [])
        if session_id
        else [v for vlist in violation_log.values() for v in vlist]
    )

    class_counts: dict[str, int] = defaultdict(int)
    conf_sum = 0.0
    for v in violations:
        class_counts[v["class"]] += 1
        conf_sum += v["confidence"]

    return {
        "total_violations": len(violations),
        "unique_plates": len({v["plate"] for v in violations if v["plate"] != "UNKNOWN"}),
        "avg_confidence": round(conf_sum / len(violations), 3) if violations else 0,
        "by_class": dict(class_counts),
        "sessions": len(violation_log),
    }


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
