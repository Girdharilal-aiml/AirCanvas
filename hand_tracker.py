"""
hand_tracker.py
---------------
Hand detection using the MediaPipe Tasks API (mediapipe >= 0.10).

FIX: Finger detection now uses distance-from-wrist method instead of
simple y-coordinate comparison. Works correctly at any hand angle/tilt.
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple
import urllib.request
import os

# ── Landmark indices ──────────────────────────────────────────────────────────
WRIST       = 0
THUMB_TIP   = 4
THUMB_IP    = 3
INDEX_TIP   = 8
INDEX_MCP   = 5
MIDDLE_TIP  = 12
MIDDLE_MCP  = 9
RING_TIP    = 16
RING_MCP    = 13
PINKY_TIP   = 20
PINKY_MCP   = 17

MODEL_FILE = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

LANDMARK_COLOR   = (0, 255, 0)
CONNECTION_COLOR = (200, 200, 200)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

# Destructive gestures need this many consecutive frames before firing
FIST_CONFIRM_FRAMES     = 15
THUMBSUP_CONFIRM_FRAMES = 15

# Tip must be this much farther from wrist than its MCP knuckle to count as "up"
# Increase if fingers trigger too easily; decrease if hard to detect
EXTENSION_RATIO = 1.2


@dataclass
class HandState:
    index_tip:    Tuple[int, int]
    landmarks:    list
    is_index_up:  bool
    is_middle_up: bool
    is_ring_up:   bool
    is_pinky_up:  bool
    is_thumb_up:  bool
    is_fist:      bool
    is_thumbs_up: bool


def _download_model() -> None:
    if os.path.exists(MODEL_FILE):
        return
    print("[INFO] Downloading MediaPipe hand model (~26 MB) — please wait...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print(f"[INFO] Model saved: {MODEL_FILE}")
    except Exception as e:
        raise RuntimeError(
            f"Download failed: {e}\n"
            f"Manually download from:\n  {MODEL_URL}\n"
            f"and place '{MODEL_FILE}' next to main.py"
        )


def _dist3d(a, b) -> float:
    """3D Euclidean distance between two MediaPipe landmarks."""
    return np.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)


class HandTracker:
    """
    Robust finger detection using the wrist-distance method.

    WHY THE OLD METHOD FAILED:
      Old: finger_up = (tip.y < pip.y)
      This only works when the hand is perfectly upright. When you tilt
      or rotate your hand even slightly, the y-coordinates flip and the
      detection becomes completely wrong — middle finger folded looks like
      index finger up, etc.

    THE FIX — wrist distance ratio:
      New: finger_up = dist(tip, wrist) > dist(mcp, wrist) * 1.2

      Physics: When a finger is EXTENDED, its tip is far from your palm.
               When a finger is CURLED,   its tip is close to your palm.
      The wrist is a stable proxy for the palm center.
      This ratio works at ANY hand angle because distance is rotation-invariant.
    """

    SMOOTHING_WINDOW = 9

    def __init__(self) -> None:
        _download_model()

        options = HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_FILE),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

        self._x_buf: deque = deque(maxlen=self.SMOOTHING_WINDOW)
        self._y_buf: deque = deque(maxlen=self.SMOOTHING_WINDOW)

        self._fist_frames:     int = 0
        self._thumbsup_frames: int = 0

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, Optional[HandState]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        annotated = frame.copy()
        hand_state: Optional[HandState] = None

        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            h, w = frame.shape[:2]
            self._draw_landmarks(annotated, lms, w, h)
            hand_state = self._build_state(lms, w, h)
        else:
            self._fist_frames     = 0
            self._thumbsup_frames = 0

        return annotated, hand_state

    def release(self) -> None:
        self._landmarker.close()

    # ── Private ───────────────────────────────────────────────────────────────

    def _draw_landmarks(self, frame, lms, w, h) -> None:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], CONNECTION_COLOR, 1, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(frame, pt, 3, LANDMARK_COLOR, -1, cv2.LINE_AA)

    def _smooth(self, x: int, y: int) -> Tuple[int, int]:
        self._x_buf.append(x)
        self._y_buf.append(y)
        return int(np.mean(self._x_buf)), int(np.mean(self._y_buf))

    def _finger_extended(self, lms, tip_idx: int, mcp_idx: int) -> bool:
        """
        Returns True if the finger is extended (open).

        Method: compare 3D distance of fingertip vs knuckle (MCP) from wrist.
        An extended finger has tip much farther from wrist than the knuckle.
        A curled finger has tip almost as close to wrist as the knuckle.
        """
        wrist    = lms[WRIST]
        tip_dist = _dist3d(lms[tip_idx], wrist)
        mcp_dist = _dist3d(lms[mcp_idx], wrist)
        return tip_dist > mcp_dist * EXTENSION_RATIO

    def _thumb_extended(self, lms) -> bool:
        """
        Thumb detection: tip farther from wrist than IP joint,
        AND tip not tucked close to the index knuckle.
        """
        wrist    = lms[WRIST]
        tip_dist = _dist3d(lms[THUMB_TIP], wrist)
        ip_dist  = _dist3d(lms[THUMB_IP],  wrist)
        extended   = tip_dist > ip_dist * 1.15
        not_tucked = _dist3d(lms[THUMB_TIP], lms[INDEX_MCP]) > 0.06
        return extended and not_tucked

    def _build_state(self, lms, w: int, h: int) -> HandState:
        raw_x = int(lms[INDEX_TIP].x * w)
        raw_y = int(lms[INDEX_TIP].y * h)
        sx, sy = self._smooth(raw_x, raw_y)

        idx_up   = self._finger_extended(lms, INDEX_TIP,  INDEX_MCP)
        mid_up   = self._finger_extended(lms, MIDDLE_TIP, MIDDLE_MCP)
        ring_up  = self._finger_extended(lms, RING_TIP,   RING_MCP)
        pinky_up = self._finger_extended(lms, PINKY_TIP,  PINKY_MCP)
        thumb_up = self._thumb_extended(lms)

        raw_fist     = not (idx_up or mid_up or ring_up or pinky_up or thumb_up)
        raw_thumbsup = thumb_up and not (idx_up or mid_up or ring_up or pinky_up)

        self._fist_frames     = (self._fist_frames + 1)     if raw_fist     else 0
        self._thumbsup_frames = (self._thumbsup_frames + 1) if raw_thumbsup else 0

        return HandState(
            index_tip=(sx, sy),
            landmarks=lms,
            is_index_up=idx_up,
            is_middle_up=mid_up,
            is_ring_up=ring_up,
            is_pinky_up=pinky_up,
            is_thumb_up=thumb_up,
            is_fist      = self._fist_frames     >= FIST_CONFIRM_FRAMES,
            is_thumbs_up = self._thumbsup_frames >= THUMBSUP_CONFIRM_FRAMES,
        )