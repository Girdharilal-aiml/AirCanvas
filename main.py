"""
main.py
-------
AirDraw – Virtual Air Drawing with Hand Gestures
-------------------------------------------------
Entry point that ties together HandTracker, Canvas, and utility helpers.

Run:
    python main.py

Keyboard shortcuts:
    Q / ESC   → Quit
    C         → Clear canvas
    Z         → Undo last stroke
    +/-       → Increase / decrease brush thickness
    S         → Save screenshot manually
"""

import cv2
import sys
import time
from hand_tracker import HandTracker
from canvas import Canvas, TOOLBAR_HEIGHT
from utils import (
    FPSCounter,
    GestureCooldown,
    draw_mode_badge,
    draw_fps,
    draw_fingertip_indicator,
    draw_notification,
    put_text_with_shadow,
)

# ── Configuration ─────────────────────────────────────────────────────────────
CAMERA_INDEX: int   = 0       # change to 1, 2, … if built-in cam is wrong
TARGET_FPS:   int   = 30
WINDOW_NAME:  str   = "AirDraw – Air Drawing Canvas"

# Notification display duration (seconds)
NOTIF_DURATION: float = 1.8

# Gesture cooldowns (seconds)
COOLDOWN_FIST:     float = 1.5
COOLDOWN_THUMBSUP: float = 2.0


def main() -> None:
    """Main application loop."""

    # ── Camera setup ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera (index {CAMERA_INDEX}).")
        print("  Try changing CAMERA_INDEX in main.py to 1 or 2.")
        sys.exit(1)

    # Request a reasonable resolution; camera will use the closest supported one
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera opened: {actual_w}×{actual_h}")

    # ── Object creation ──────────────────────────────────────────────────────
    tracker  = HandTracker()
    canvas   = Canvas(actual_w, actual_h)
    fps_ctr  = FPSCounter()
    cooldown = GestureCooldown()

    # ── State variables ──────────────────────────────────────────────────────
    mode: str             = "SELECT"    # "DRAW" | "SELECT"
    prev_mode: str        = "SELECT"
    pen_down: bool        = False       # True when actively drawing

    notif_text: str       = ""
    notif_until: float    = 0.0         # epoch time when notif expires

    # Window
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, actual_w, actual_h)

    print("[INFO] AirDraw started. Press Q or ESC to quit.")
    print("[INFO] Gestures: index finger = draw, index+middle = select,")
    print("       fist = clear canvas, thumbs-up = save screenshot.")

    # ── Main loop ────────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Dropped frame.")
            continue

        # Mirror for natural interaction
        frame = cv2.flip(frame, 1)

        # Run hand detection
        annotated, hand = tracker.process_frame(frame)

        # ── Gesture & drawing logic ──────────────────────────────────────────
        if hand is not None:
            tip = hand.index_tip

            # ── Gesture: THUMBS UP → Save ────────────────────────────────────
            if hand.is_thumbs_up and cooldown.can_fire("thumbsup"):
                cooldown.fire("thumbsup")
                path = canvas.save()
                notif_text  = f"Saved: {path}"
                notif_until = time.time() + NOTIF_DURATION
                canvas.lift_pen()
                pen_down = False

            # ── Gesture: FIST → Clear ────────────────────────────────────────
            elif hand.is_fist and cooldown.can_fire("fist"):
                cooldown.fire("fist")
                canvas.clear()
                notif_text  = "Canvas Cleared!"
                notif_until = time.time() + NOTIF_DURATION
                pen_down = False

            # ── Mode: SELECT (index + middle up) ─────────────────────────────
            elif hand.is_index_up and hand.is_middle_up:
                mode = "SELECT"
                if pen_down:
                    canvas.lift_pen()
                    pen_down = False

                # Colour picking: fingertip hovering over toolbar
                if tip[1] <= TOOLBAR_HEIGHT:
                    canvas.select_color_at(tip[0], tip[1])

            # ── Mode: DRAW (only index up) ───────────────────────────────────
            elif hand.is_index_up and not hand.is_middle_up:
                mode = "DRAW"

                if not pen_down:
                    # New stroke begins
                    canvas.start_stroke()
                    pen_down = True

                canvas.add_point(tip[0], tip[1])

            # ── Resting hand: lift pen ───────────────────────────────────────
            else:
                mode = "SELECT"
                if pen_down:
                    canvas.lift_pen()
                    pen_down = False

            # Draw fingertip indicator
            draw_fingertip_indicator(annotated, tip, canvas.color_bgr)

        else:
            # Hand lost → lift pen
            if pen_down:
                canvas.lift_pen()
                pen_down = False

        # ── Composite drawing over webcam feed ───────────────────────────────
        output = canvas.composite(annotated)

        # ── HUD overlays ─────────────────────────────────────────────────────
        fps = fps_ctr.tick()
        draw_mode_badge(output, mode)
        draw_fps(output, fps)

        # Brush-size indicator
        put_text_with_shadow(
            output,
            f"Brush: {canvas.thickness}px",
            (15, 160),
            scale=0.50,
            color=(200, 200, 200),
        )

        # Colour indicator
        put_text_with_shadow(
            output,
            f"Color: {canvas.color_name}",
            (15, 185),
            scale=0.50,
            color=canvas.color_bgr,
        )

        # Notification banner
        if notif_text and time.time() < notif_until:
            draw_notification(output, notif_text)
        else:
            notif_text = ""

        # ── Help hint at bottom ───────────────────────────────────────────────
        h = actual_h
        put_text_with_shadow(
            output,
            "Q=Quit  C=Clear  Z=Undo  +/-=Brush  S=Save",
            (15, h - 12),
            scale=0.42,
            color=(160, 160, 160),
        )

        cv2.imshow(WINDOW_NAME, output)

        # ── Keyboard handling ─────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):          # Q or ESC → quit
            break
        elif key in (ord('c'), ord('C')):             # C → clear
            canvas.clear()
            notif_text  = "Canvas Cleared!"
            notif_until = time.time() + NOTIF_DURATION
        elif key in (ord('z'), ord('Z')):             # Z → undo
            canvas.undo()
            notif_text  = "Undo!"
            notif_until = time.time() + NOTIF_DURATION
        elif key in (ord('+'), ord('=')):             # + → thicker brush
            canvas.increase_thickness()
        elif key in (ord('-'), ord('_')):             # - → thinner brush
            canvas.decrease_thickness()
        elif key in (ord('s'), ord('S')):             # S → save
            path = canvas.save()
            notif_text  = f"Saved: {path}"
            notif_until = time.time() + NOTIF_DURATION

    # ── Cleanup ──────────────────────────────────────────────────────────────
    print("[INFO] Shutting down AirDraw.")
    tracker.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
