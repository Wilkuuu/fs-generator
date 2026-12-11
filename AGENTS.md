# FS-Generator - Agent Instructions

## Project Overview

FS-Generator is a web application that processes video files using MediaPipe pose estimation 
to automatically generate `.funscript` files — JSON-based scripts that control haptic devices 
synchronized with video content.

## Architecture

```
backend/           Python FastAPI backend
  main.py          API routes, WebSocket, file serving
  pose_tracker.py  MediaPipe pose estimation, landmark extraction
  funscript.py     Funscript generation, smoothing, export

frontend/          Vanilla JS single-page application
  index.html       Main page structure
  css/style.css    Dark theme styling
  js/app.js        Main controller, state management
  js/videoPlayer.js Video player with pose overlay canvas
  js/timeline.js   Funscript timeline editor (canvas-based)
  js/api.js        Backend API communication (REST + WebSocket)
```

## Key Concepts

### Funscript Format
```json
{
  "version": "1.0",
  "inverted": false,
  "range": 99,
  "actions": [
    { "at": 1000, "pos": 0 },
    { "at": 2000, "pos": 99 }
  ]
}
```
- `at`: timestamp in milliseconds
- `pos`: position 0-99 (0=bottom, 99=top)
- Actions are interpolated linearly between points

### MediaPipe Landmarks
33 body landmarks (see `LANDMARK_NAMES` in `pose_tracker.py`).
Simplified groups in `SIMPLIFIED_GROUPS` (head, hands, feet, hips, knees).

### Processing Pipeline
1. Video upload → stored in `uploads/`
2. Frame-by-frame MediaPipe processing → landmarks stored in memory
3. User selects tracking point (landmark group or individual landmark)
4. Y-axis values extracted, normalized, smoothed (Savitzky-Golay filter)
5. Subsampled to target rate → funscript actions generated
6. User can manually edit on timeline → export .funscript

## Extension Points (TODO for future agents)

### Funscript v2 quality (priority)
Offline pipeline writes `final.v1.funscript` (fallback, OFS-style extrema — currently preferred)
and experimental `final.v2.funscript` (`generate_absolute_shaft` — tip/base timing + denser fast beats).

**v2 is acceptable but still broken in practice — fix next:**
- **Gubi amplitudy** — in places the stroke does not stay full 0↔99 / feels weak vs real motion
- **Nie odczytuje patternu** — misses stroke rhythm/tempo, especially in fast or repeating sections
- **Dziwne przerwy w schemacie** — invents odd gaps / breaks in the action pattern mid-stroke

Keep `final.v1` as the emergency default until v2 matches or beats it on amplitude, pattern, and continuity.

### Multi-Axis Support
Currently only Y-axis tracking. The architecture supports adding:
- **X-axis** (lateral movement) → L1/surge axis
- **Z-axis** (depth from camera) → L2/sway axis  
- **Rotation** → R0/R1/R2 axes
- Each axis would generate a separate `.funscript` file or a multi-axis bundle

To implement: 
- `pose_tracker.extract_tracking_curve()` already accepts `axis` parameter
- Add axis selection UI in controls panel
- Generate multiple funscript files (naming convention: `video.L0.funscript`, etc.)

### Advanced Tracking
- Optical flow for custom (non-landmark) point tracking
- Object detection for specific body part tracking
- Multi-person tracking (MediaPipe supports `num_poses`)

### Improved Smoothing
- Peak detection to preserve important movement peaks
- Adaptive smoothing (more smoothing in noisy areas, less in clean movement)
- Rhythm detection for periodic movements

### Timeline Enhancements
- Copy/paste sections
- Pattern repeat/loop
- Undo/redo stack
- Multiple timeline layers for multi-axis

### Export Formats
- CSV export for analysis
- Heatmap visualization
- Compatibility with OFS (OpenFunScripter) format

## Tech Stack
- **Backend**: Python 3.10+, FastAPI, OpenCV, MediaPipe, NumPy, SciPy
- **Frontend**: Vanilla JS (ES6 modules), HTML5 Canvas, CSS Grid
- **Communication**: REST API + WebSocket for live processing progress

## Running
```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```
Open http://localhost:8000
