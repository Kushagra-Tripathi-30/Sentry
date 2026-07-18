"""
face_engine.py
--------------
The AI/ML core of the system. Two independent models are used:

1. FACE DETECTION + RECOGNITION
   - Detection: HOG + Linear SVM (dlib, via face_recognition.face_locations)
   - Recognition: a pretrained ResNet-34 (dlib) produces a 128-dimension
     embedding per face. Recognition is NOT a trained classifier here --
     it's nearest-neighbor matching by Euclidean distance between the live
     embedding and every stored embedding. This is the standard approach
     used by FaceNet-style systems and is what the `face_recognition`
     library wraps.

2. LIVENESS DETECTION (anti-spoofing)
   - Uses dlib's 68-point facial landmark predictor to locate the eyes,
     then computes the Eye Aspect Ratio (EAR) across consecutive frames.
     A real person blinks (EAR dips below a threshold then recovers);
     a printed photo or static image held up to the camera never will.
     This is a lightweight, explainable, classical-CV liveness check --
     appropriate for an intermediate project (a full anti-spoofing CNN
     trained on real/fake datasets would be the production-grade version).

Model files:
   - Face detection + recognition models ship inside `face_recognition` / dlib.
   - The 68-point landmark predictor must be downloaded separately (see README):
     shape_predictor_68_face_landmarks.dat  (~99 MB, from dlib.net)
"""

import os
import numpy as np
import face_recognition
import dlib
from scipy.spatial import distance as dist

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
LANDMARK_MODEL_PATH = os.path.join(MODEL_DIR, "shape_predictor_68_face_landmarks.dat")

# Recognition threshold: distances below this are considered a match.
# 0.6 is the default/standard threshold recommended by dlib's face rec model.
RECOGNITION_THRESHOLD = 0.55

# EAR threshold below which an eye is considered "closed"
EAR_THRESHOLD = 0.21
# Consecutive frames the EAR must stay low, then recover, to count as a blink
EAR_CONSEC_FRAMES = 2

_landmark_predictor = None
_detector = None


def _get_landmark_predictor():
    """Lazy-load the dlib landmark predictor (only needed for liveness checks)."""
    global _landmark_predictor, _detector
    if _landmark_predictor is None:
        if not os.path.exists(LANDMARK_MODEL_PATH):
            raise FileNotFoundError(
                f"Missing {LANDMARK_MODEL_PATH}. Download it from "
                "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 "
                "and decompress it into backend/models/. See README.md."
            )
        _landmark_predictor = dlib.shape_predictor(LANDMARK_MODEL_PATH)
        _detector = dlib.get_frontal_face_detector()
    return _landmark_predictor, _detector


# Indices for the eye landmarks within dlib's 68-point scheme
LEFT_EYE_IDX = list(range(42, 48))
RIGHT_EYE_IDX = list(range(36, 42))


def eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """
    Standard EAR formula (Soukupova & Cech, 2016):
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    Vertical eye distances over horizontal eye distance. Drops sharply
    when the eye closes.
    """
    a = dist.euclidean(eye_points[1], eye_points[5])
    b = dist.euclidean(eye_points[2], eye_points[4])
    c = dist.euclidean(eye_points[0], eye_points[3])
    return (a + b) / (2.0 * c)


def get_average_ear(frame_bgr_as_rgb: np.ndarray) -> float | None:
    """
    Runs the landmark predictor on a single frame and returns the average
    EAR across both eyes, or None if no face / landmarks were found.
    Call this across several consecutive frames and look for a dip-then-
    recover pattern to confirm a blink (see LivenessTracker below).
    """
    predictor, detector = _get_landmark_predictor()
    gray = frame_bgr_as_rgb
    faces = detector(gray, 0)
    if len(faces) == 0:
        return None
    shape = predictor(gray, faces[0])
    coords = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])
    left_ear = eye_aspect_ratio(coords[LEFT_EYE_IDX])
    right_ear = eye_aspect_ratio(coords[RIGHT_EYE_IDX])
    return (left_ear + right_ear) / 2.0


class LivenessTracker:
    """
    Keeps a short rolling history of EAR values per enrollment/attendance
    session to detect a blink pattern over several frames sent from the
    frontend (the frontend posts a short burst of frames, ~1 every 200ms).
    """

    def __init__(self):
        self.ear_history: list[float] = []
        self.blink_detected = False
        self._below_threshold_run = 0

    def update(self, ear: float | None):
        if ear is None:
            return
        self.ear_history.append(ear)
        if ear < EAR_THRESHOLD:
            self._below_threshold_run += 1
        else:
            if self._below_threshold_run >= EAR_CONSEC_FRAMES:
                self.blink_detected = True
            self._below_threshold_run = 0

    @property
    def is_live(self) -> bool:
        return self.blink_detected


# ---------- face detection + recognition ----------

def get_face_encodings(rgb_image: np.ndarray):
    """
    Detects all faces in an RGB image and returns their 128-d embeddings
    plus bounding boxes. Empty lists if no face is found.
    """
    face_locations = face_recognition.face_locations(rgb_image, model="hog")
    encodings = face_recognition.face_encodings(rgb_image, face_locations)
    return encodings, face_locations


def match_face(encoding: np.ndarray, known_embeddings: list[np.ndarray]):
    """
    Nearest-neighbor match: computes Euclidean distance from `encoding` to
    every known embedding and returns (best_index, distance) or (None, None)
    if there are no known embeddings or none pass the threshold.
    """
    if not known_embeddings:
        return None, None
    distances = face_recognition.face_distance(known_embeddings, encoding)
    best_index = int(np.argmin(distances))
    best_distance = float(distances[best_index])
    if best_distance <= RECOGNITION_THRESHOLD:
        return best_index, best_distance
    return None, best_distance
