"""
main.py
-------
FastAPI backend for the AI-Based Smart Attendance Monitoring System.

Endpoints:
  POST /api/students/enroll     -> register a new student (name, roll_no, image)
  GET  /api/students            -> list enrolled students
  DELETE /api/students/{id}     -> remove a student
  POST /api/attendance/scan     -> submit one live frame; runs detection+liveness+recognition
  GET  /api/attendance          -> list attendance records (optionally filtered by date)
  GET  /api/attendance/export   -> CSV export of attendance
  GET  /api/health              -> simple healthcheck
"""

import base64
import csv
import io
import uuid
from datetime import date

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import database as db
import face_engine as fe

app = FastAPI(title="Smart Attendance System API")

# Allow the React dev server to call this API directly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory liveness trackers, keyed by a session id the frontend generates
# per "scan session" (i.e. per person standing in front of the camera).
_liveness_sessions: dict[str, fe.LivenessTracker] = {}


@app.on_event("startup")
def startup():
    db.init_db()


# ---------- helpers ----------

def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decodes a data-URL/base64 JPEG/PNG string into an RGB numpy array."""
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    img_bytes = base64.b64decode(b64_string)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------- schemas ----------

class EnrollRequest(BaseModel):
    roll_no: str
    name: str
    image_base64: str  # single clear frontal-face frame


class ScanRequest(BaseModel):
    session_id: str
    image_base64: str
    check_liveness: bool = True


# ---------- students ----------

@app.post("/api/students/enroll")
def enroll_student(payload: EnrollRequest):
    rgb = decode_base64_image(payload.image_base64)
    encodings, locations = fe.get_face_encodings(rgb)

    if len(encodings) == 0:
        raise HTTPException(status_code=400, detail="No face detected in the image.")
    if len(encodings) > 1:
        raise HTTPException(status_code=400, detail="Multiple faces detected — submit one person at a time.")

    try:
        db.add_student(payload.roll_no, payload.name, encodings[0])
    except Exception as e:
        if "UNIQUE constraint" in str(e):
            raise HTTPException(status_code=409, detail=f"Roll number {payload.roll_no} is already enrolled.")
        raise HTTPException(status_code=500, detail=str(e))

    return {"status": "ok", "message": f"{payload.name} enrolled successfully."}


@app.get("/api/students")
def list_students():
    return db.get_all_students()


@app.delete("/api/students/{student_id}")
def remove_student(student_id: int):
    db.delete_student(student_id)
    return {"status": "ok"}


# ---------- attendance / live recognition ----------

@app.post("/api/attendance/session/start")
def start_session():
    session_id = str(uuid.uuid4())
    _liveness_sessions[session_id] = fe.LivenessTracker()
    return {"session_id": session_id}


@app.post("/api/attendance/scan")
def scan_frame(payload: ScanRequest):
    """
    Called repeatedly (every ~300-500ms) by the frontend while a person
    stands in front of the camera. Runs:
      1. Face detection + recognition against enrolled students
      2. Liveness tracking (accumulates blink evidence across calls)
      3. Marks attendance once a match is found AND liveness has passed
         AND the student hasn't already been marked today.
    """
    rgb = decode_base64_image(payload.image_base64)

    ids, names, rolls, embeddings = db.get_all_embeddings()
    encodings, locations = fe.get_face_encodings(rgb)

    if len(encodings) == 0:
        return {"status": "no_face", "message": "No face detected."}

    encoding = encodings[0]
    match_idx, distance = fe.match_face(encoding, embeddings)

    result = {
        "status": "unrecognized",
        "face_box": locations[0],
        "distance": distance,
    }

    tracker = _liveness_sessions.get(payload.session_id)
    if tracker is None:
        tracker = fe.LivenessTracker()
        _liveness_sessions[payload.session_id] = tracker

    if payload.check_liveness:
        try:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # Reuse the face box face_recognition already found above instead
            # of running a second full-frame detector — keeps this fast
            # enough to actually catch a blink between polls.
            ear = fe.get_average_ear_from_box(gray, locations[0])
            tracker.update(ear)
            result["ear_debug"] = round(ear, 3) if ear is not None else None
        except FileNotFoundError as e:
            # Landmark model not downloaded — degrade gracefully, skip liveness.
            result["liveness_warning"] = str(e)
            tracker.blink_detected = True  # fail-open in dev mode

    if match_idx is None:
        return result

    student_id = ids[match_idx]
    result.update({
        "status": "recognized",
        "student_id": student_id,
        "name": names[match_idx],
        "roll_no": rolls[match_idx],
        "confidence": round(1 - distance, 3),
        "liveness_passed": tracker.is_live,
    })

    if not payload.check_liveness or tracker.is_live:
        if db.has_marked_today(student_id):
            result["status"] = "already_marked"
        else:
            db.mark_attendance(student_id, confidence=1 - distance, liveness_passed=tracker.is_live)
            result["status"] = "marked"
    else:
        result["status"] = "awaiting_liveness"

    return result


@app.get("/api/attendance")
def list_attendance(event_date: str | None = None):
    return db.get_attendance(event_date)


@app.get("/api/attendance/export")
def export_attendance(event_date: str | None = None):
    rows = db.get_attendance(event_date)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Roll No", "Name", "Date", "Time", "Confidence", "Liveness Passed"])
    for r in rows:
        writer.writerow([r["roll_no"], r["name"], r["event_date"], r["event_time"],
                          r["confidence"], bool(r["liveness_passed"])])
    buffer.seek(0)
    filename = f"attendance_{event_date or 'all'}.csv"
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/api/health")
def health():
    return {"status": "ok", "date": date.today().isoformat()}
