"""
utils.py
--------
Shared utility functions for AirDraw:
- FPS calculation
- On-screen UI text helpers
- Gesture cooldown management
- Distance / geometry helpers
"""

import cv2
import numpy as np
import time
from typing import Tuple


# ── UI constants ─────────────────────────────────────────────────────────────
FONT         = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE   = 0.65
FONT_THICK   = 1
TEXT_COLOR   = (255, 255, 255)          # white
SHADOW_COLOR = (0, 0, 0)               # black shadow for readability


# ── FPS tracker ──────────────────────────────────────────────────────────────

class FPSCounter:
    """
    Exponential moving-average FPS counter.
    More stable than a simple per-frame delta.
    """

    ALPHA: float = 0.05     # smoothing factor (lower = smoother)

    def __init__(self) -> None:
        self._prev_time: float = time.perf_counter()
        self.fps: float = 0.0

    def tick(self) -> float:
        """Call once per frame; returns current smoothed FPS."""
        now  = time.perf_counter()
        dt   = now - self._prev_time
        self._prev_time = now
        inst_fps = 1.0 / dt if dt > 0 else 0.0
        # EMA update
        self.fps = self.fps + self.ALPHA * (inst_fps - self.fps)
        return self.fps


# ── Gesture cooldown ─────────────────────────────────────────────────────────

class GestureCooldown:
    """
    Prevents a gesture from firing repeatedly while held.
    Each named gesture has its own cooldown timer.
    """

    def __init__(self, seconds: float = 1.5) -> None:
        self._cooldown = seconds
        self._last_fire: dict[str, float] = {}

    def can_fire(self, gesture_name: str) -> bool:
        """Returns True if the gesture can fire now (cooldown elapsed)."""
        now   = time.perf_counter()
        last  = self._last_fire.get(gesture_name, 0.0)
        return (now - last) >= self._cooldown

    def fire(self, gesture_name: str) -> None:
        """Record that the gesture just fired."""
        self._last_fire[gesture_name] = time.perf_counter()

    def reset(self, gesture_name: str) -> None:
        """Reset cooldown (allow immediate re-fire)."""
        self._last_fire.pop(gesture_name, None)


# ── Drawing helpers ──────────────────────────────────────────────────────────

def put_text_with_shadow(
    frame: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    scale: float = FONT_SCALE,
    color: Tuple[int, int, int] = TEXT_COLOR,
    thickness: int = FONT_THICK,
) -> None:
    """Draw text with a 1-pixel drop shadow for readability."""
    x, y = pos
    # Shadow
    cv2.putText(frame, text, (x + 1, y + 1),
                FONT, scale, SHADOW_COLOR, thickness + 1, cv2.LINE_AA)
    # Foreground
    cv2.putText(frame, text, (x, y),
                FONT, scale, color, thickness, cv2.LINE_AA)


def draw_mode_badge(
    frame: np.ndarray,
    mode: str,
    x: int = 15,
    y: int = 100,
) -> None:
    """
    Renders a coloured pill badge showing the current mode:
    DRAW MODE → green
    SELECT MODE → blue
    """
    color_map = {
        "DRAW":   (0, 200, 60),
        "SELECT": (255, 140, 0),
    }
    badge_color = color_map.get(mode, (100, 100, 100))
    label = f"  {mode} MODE  "

    (tw, th), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICK)
    pad = 6
    # Background pill
    cv2.rectangle(frame,
                  (x - pad, y - th - pad),
                  (x + tw + pad, y + baseline + pad),
                  badge_color, -1, cv2.LINE_AA)
    cv2.putText(frame, label, (x, y), FONT, FONT_SCALE,
                (255, 255, 255), FONT_THICK, cv2.LINE_AA)


def draw_fps(frame: np.ndarray, fps: float, x: int = 15, y: int = 135) -> None:
    """Render FPS counter."""
    put_text_with_shadow(frame, f"FPS: {fps:.1f}", (x, y),
                         scale=0.55, color=(180, 255, 180))


def draw_fingertip_indicator(
    frame: np.ndarray,
    pos: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 255, 255),
    radius: int = 10,
) -> None:
    """Animated-looking ring at the fingertip position."""
    cv2.circle(frame, pos, radius,     color, 2, cv2.LINE_AA)
    cv2.circle(frame, pos, radius // 3, color, -1, cv2.LINE_AA)


def draw_notification(
    frame: np.ndarray,
    text: str,
    y_frac: float = 0.45,
    color: Tuple[int, int, int] = (0, 220, 255),
) -> None:
    """
    Centred on-screen notification (e.g., "Canvas Cleared!", "Saved!").
    """
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.9, 2)
    x = (w - tw) // 2
    y = int(h * y_frac)
    # Semi-transparent backing
    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 20, y - th - 10), (x + tw + 20, y + 10),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    put_text_with_shadow(frame, text, (x, y), scale=0.9, color=color, thickness=2)


def euclidean(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
    """Return Euclidean distance between two 2-D points."""
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def clamp(value: int, lo: int, hi: int) -> int:
    """Clamp value to [lo, hi]."""
    return max(lo, min(hi, value))
