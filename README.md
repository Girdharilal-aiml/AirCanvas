# ✋ AirCanvas — Draw in the Air with Hand Gestures

> A real-time virtual drawing application that lets you paint on screen using just your hand and a webcam — no touch screen needed.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Mac%20%7C%20Linux-lightgrey)

---

## 📸 Demo

> Point your index finger at the camera and start drawing!

| Gesture | Action |
|--------|--------|
| ☝️ Index finger only | Draw mode — fingertip traces strokes |
| ✌️ Index + middle finger | Select mode — pick colours from toolbar |
| ✊ Closed fist (hold) | Clear the canvas |
| 👍 Thumbs up (hold) | Save drawing as PNG |

---

## ✨ Features

- 🖐️ **Real-time hand tracking** using MediaPipe (21 landmarks)
- 🎨 **6 colours** — Red, Green, Blue, Yellow, White, Eraser
- 🖊️ **Smooth drawing** using Catmull-Rom spline interpolation
- 🔄 **Undo support** — press `Z` to undo last stroke
- 💾 **Auto-save** — timestamped PNGs saved to `saved_drawings/`
- 🛡️ **Gesture confirmation** — fist must be held ~0.5s to prevent accidental clears
- 📐 **Rotation-invariant** finger detection — works at any hand angle
- ⚡ **25–30 FPS** on a standard laptop webcam

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/AirCanvas.git
cd AirCanvas
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run
```bash
python main.py
```

> **First run:** The app will automatically download the MediaPipe hand model (~26 MB). This only happens once.

---

## 🎮 Controls

| Input | Action |
|-------|--------|
| ☝️ Index finger only | **Draw** |
| ✌️ Index + middle finger | **Select mode** / colour picking |
| ✊ Fist (hold ~0.5s) | **Clear canvas** |
| 👍 Thumbs up (hold ~0.5s) | **Save as PNG** |
| `Q` / `ESC` | Quit |
| `C` | Clear canvas |
| `Z` | Undo |
| `+` / `-` | Brush size up / down |
| `S` | Save screenshot |

---

## 📁 Project Structure

```
AirCanvas/
├── main.py           # Entry point — camera loop, gesture routing, HUD
├── hand_tracker.py   # MediaPipe wrapper, landmark detection, gesture classification
├── canvas.py         # Drawing layer, spline smoothing, colour toolbar, undo/save
├── utils.py          # FPS counter, cooldown timer, UI helpers
├── requirements.txt  # Dependencies
└── README.md
```

---

## 🧠 How It Works

### Hand Tracking
MediaPipe detects **21 hand landmarks** per frame. Each landmark is a 3D point `(x, y, z)` normalized to the frame size.

### Finger Detection (Rotation-Invariant)
Instead of comparing y-coordinates (which breaks when the hand is tilted), AirCanvas uses a **wrist-distance ratio**:

```python
# A finger is extended if its tip is significantly farther
# from the wrist than its knuckle (MCP joint)
tip_dist = distance(fingertip, wrist)
mcp_dist = distance(knuckle,   wrist)
is_extended = tip_dist > mcp_dist * 1.2
```

This works at **any hand angle** because distance is rotation-invariant.

### Stroke Smoothing
Raw finger coordinates are first averaged over a 9-frame sliding window, then drawn using **Catmull-Rom spline interpolation** for smooth, natural curves.

### Gesture Safety
Destructive gestures (clear, save) require the gesture to be held for **15 consecutive frames** (~0.5s). This prevents accidental triggers from brief detection glitches during fast movement.

---

## 📦 Requirements

```
opencv-python>=4.9.0
mediapipe>=0.10.9
numpy>=1.26.0
```

Install with:
```bash
pip install -r requirements.txt
```

---

## 🐛 Troubleshooting

| Problem | Fix |
|---------|-----|
| `No module named 'cv2'` | Run `python -m pip install opencv-python` |
| `module 'mediapipe' has no attribute 'solutions'` | You're on mediapipe 0.10+ — use the latest `hand_tracker.py` from this repo |
| Camera not found | Change `CAMERA_INDEX = 0` to `1` or `2` in `main.py` |
| Low FPS | Change resolution to 640×480 in `main.py` |
| Hand not detected | Improve lighting; keep hand 40–80cm from camera |
| Drawing feels laggy | Reduce `SMOOTHING_WINDOW` from 9 to 5 in `hand_tracker.py` |

---

## 🤝 Contributing

Pull requests are welcome! Some ideas for contributions:

- [ ] Multi-hand support
- [ ] Shape recognition (circle, rectangle auto-completion)
- [ ] Custom gesture training with ML
- [ ] Export as SVG
- [ ] PyQt6 desktop app wrapper

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google for hand landmark detection
- [OpenCV](https://opencv.org/) for real-time video processing
