"""
canvas.py
---------
Drawing layer with Catmull-Rom spline interpolation for smooth strokes.
"""

import cv2
import numpy as np
import os
from datetime import datetime
from typing import Tuple, List, Optional

COLORS: dict = {
    "Red":    (0,   0,   255),
    "Green":  (0,   200, 0),
    "Blue":   (255, 0,   0),
    "Yellow": (0,   220, 220),
    "White":  (255, 255, 255),
    "Eraser": (0,   0,   0),
}

TOOLBAR_HEIGHT: int = 70
COLOR_BOX_W:    int = 90
COLOR_BOX_H:    int = 50
COLOR_BOX_TOP:  int = 10

DEFAULT_THICKNESS: int = 8
ERASER_THICKNESS:  int = 40
MAX_UNDO_STEPS:    int = 20
SAVE_DIR:          str = "saved_drawings"

# Minimum pixel distance between recorded points (reduces redundant points)
MIN_POINT_DIST: int = 4


def _catmull_rom_segment(
    p0: np.ndarray, p1: np.ndarray,
    p2: np.ndarray, p3: np.ndarray,
    num_points: int = 10,
) -> List[Tuple[int, int]]:
    """
    Generate interpolated points along one Catmull-Rom spline segment.
    This gives smooth curves through the control points p1 → p2.
    """
    pts = []
    for i in range(num_points):
        t  = i / num_points
        t2 = t * t
        t3 = t2 * t
        # Catmull-Rom basis
        v = 0.5 * (
            (2 * p1) +
            (-p0 + p2) * t +
            (2*p0 - 5*p1 + 4*p2 - p3) * t2 +
            (-p0 + 3*p1 - 3*p2 + p3) * t3
        )
        pts.append((int(v[0]), int(v[1])))
    return pts


class Canvas:
    """
    Transparent drawing layer with:
    - Catmull-Rom spline interpolation (smooth curves, not jagged lines)
    - Stroke undo history
    - Colour toolbar
    - PNG save
    """

    def __init__(self, width: int, height: int) -> None:
        self.width  = width
        self.height = height
        self._canvas: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
        self._history: List[np.ndarray] = []
        self._current_stroke: List[Tuple[int, int]] = []
        self._stroke_committed = True

        self.color_name = "Red"
        self.color_bgr:  Tuple[int, int, int] = COLORS["Red"]
        self.thickness:  int = DEFAULT_THICKNESS

        self._color_names: List[str] = list(COLORS.keys())
        self._box_positions: List[int] = []
        self._compute_toolbar_positions(width)

        os.makedirs(SAVE_DIR, exist_ok=True)

    # ── Drawing API ───────────────────────────────────────────────────────────

    def start_stroke(self) -> None:
        """Call when the pen touches down for a new stroke."""
        if not self._stroke_committed:
            self._commit_stroke()
        self._stroke_committed = False
        self._current_stroke = []

    def add_point(self, x: int, y: int) -> None:
        """
        Add a point to the current stroke and redraw using spline smoothing.
        Uses Catmull-Rom interpolation once we have enough points,
        falls back to simple line for the first 2 points.
        """
        if y < TOOLBAR_HEIGHT:
            return

        # Skip point if it's too close to the last one (avoids clumping)
        if self._current_stroke:
            px, py = self._current_stroke[-1]
            if abs(x - px) < MIN_POINT_DIST and abs(y - py) < MIN_POINT_DIST:
                return

        self._current_stroke.append((x, y))
        n = len(self._current_stroke)
        thick = ERASER_THICKNESS if self.color_name == "Eraser" else self.thickness

        if n == 2:
            # Simple line for first segment
            cv2.line(self._canvas,
                     self._current_stroke[0],
                     self._current_stroke[1],
                     self.color_bgr, thick, cv2.LINE_AA)

        elif n >= 3:
            # Use Catmull-Rom on last 4 points (pad edges with repeats)
            pts = self._current_stroke
            p0 = np.array(pts[max(0, n-4)], dtype=float)
            p1 = np.array(pts[max(0, n-3)], dtype=float)
            p2 = np.array(pts[n-2],         dtype=float)
            p3 = np.array(pts[n-1],         dtype=float)

            curve = _catmull_rom_segment(p0, p1, p2, p3, num_points=12)
            curve.append(pts[n-1])   # ensure we reach the last point

            for i in range(1, len(curve)):
                cv2.line(self._canvas, curve[i-1], curve[i],
                         self.color_bgr, thick, cv2.LINE_AA)

    def lift_pen(self) -> None:
        if not self._stroke_committed:
            self._commit_stroke()

    def clear(self) -> None:
        self._save_snapshot()
        self._canvas[:] = 0
        self._current_stroke = []
        self._stroke_committed = True

    def undo(self) -> None:
        if self._history:
            self._canvas = self._history.pop()
            self._current_stroke = []

    def save(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath  = os.path.join(SAVE_DIR, f"airdraw_{timestamp}.png")
        white_bg  = np.ones_like(self._canvas) * 255
        gray      = cv2.cvtColor(self._canvas, cv2.COLOR_BGR2GRAY)
        _, mask   = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        mask_3    = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        blended   = np.where(mask_3 > 0, self._canvas, white_bg)
        cv2.imwrite(filepath, blended)
        return filepath

    # ── Colour selection ──────────────────────────────────────────────────────

    def select_color_at(self, x: int, y: int) -> bool:
        if y > TOOLBAR_HEIGHT:
            return False
        for i, bx in enumerate(self._box_positions):
            if bx <= x <= bx + COLOR_BOX_W:
                self.set_color(self._color_names[i])
                return True
        return False

    def set_color(self, name: str) -> None:
        if name in COLORS:
            self.color_name = name
            self.color_bgr  = COLORS[name]

    def increase_thickness(self) -> None:
        self.thickness = min(self.thickness + 2, 40)

    def decrease_thickness(self) -> None:
        self.thickness = max(self.thickness - 2, 2)

    # ── Compositing ───────────────────────────────────────────────────────────

    def composite(self, frame: np.ndarray) -> np.ndarray:
        out  = frame.copy()
        gray = cv2.cvtColor(self._canvas, cv2.COLOR_BGR2GRAY)
        _, mask  = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        mask_3   = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        out = np.where(mask_3 > 0, self._canvas, out)
        self._render_toolbar(out)
        return out

    # ── Private ───────────────────────────────────────────────────────────────

    def _commit_stroke(self) -> None:
        self._save_snapshot()
        self._stroke_committed = True

    def _save_snapshot(self) -> None:
        if len(self._history) >= MAX_UNDO_STEPS:
            self._history.pop(0)
        self._history.append(self._canvas.copy())

    def _compute_toolbar_positions(self, width: int) -> None:
        n       = len(self._color_names)
        total_w = n * COLOR_BOX_W
        start_x = (width - total_w) // 2
        self._box_positions = [start_x + i * COLOR_BOX_W for i in range(n)]

    def _render_toolbar(self, frame: np.ndarray) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, TOOLBAR_HEIGHT), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        for i, name in enumerate(self._color_names):
            bx  = self._box_positions[i]
            bx2 = bx + COLOR_BOX_W
            by2 = COLOR_BOX_TOP + COLOR_BOX_H
            bgr = COLORS[name]

            cv2.rectangle(frame, (bx, COLOR_BOX_TOP), (bx2, by2), bgr, -1)

            if name == "Eraser":
                cv2.rectangle(frame, (bx, COLOR_BOX_TOP), (bx2, by2), (180, 180, 180), -1)
                cv2.putText(frame, "Erase", (bx + 6, COLOR_BOX_TOP + 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 50, 50), 2)

            if name == self.color_name:
                cv2.rectangle(frame, (bx - 3, COLOR_BOX_TOP - 3), (bx2 + 3, by2 + 3),
                              (255, 255, 255), 3)

            cv2.putText(frame, name, (bx + 4, by2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)