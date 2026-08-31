# Hand Movement Detector

A professional, beginner-friendly computer vision project that detects hand movements and gestures in real-time using a webcam. Perfect for college mini-projects.

---

## Project Description

This project uses **MediaPipe** and **OpenCV** to track hand landmarks through a webcam and detect both directional movements (LEFT, RIGHT, UP, DOWN) and hand gestures (Open Hand, Fist, Thumbs Up, Thumbs Down, Peace Sign). It features a polished UI with FPS counter, movement history, screenshot capability, and **gesture-based computer control** (volume, media playback). All gesture actions include deliberate hold requirements and cooldowns for safety.

Designed as an impressive yet easy-to-understand mini-project for college students learning computer vision and Python.

---

## Features

- **Real-time Hand Detection** using webcam with MediaPipe
- **Directional Movement Detection**: LEFT, RIGHT, UP, DOWN
- **Gesture Recognition**: Open Hand, Fist, Thumbs Up, Thumbs Down, Peace Sign
- **Gesture-Based Screenshot**: Hold Open Hand for 0.5s to auto-capture screenshot (with 3s cooldown)
- **Gesture-Based Computer Control**: 
  - Thumbs Up → Volume Up
  - Thumbs Down → Volume Down
  - Peace Sign → Play/Pause Media
  - All actions require 0.5s hold + 2s cooldown for deliberate, safe control
- **Professional UI**: Clean title, status indicators, color-coded display, hold progress bar
- **FPS Counter**: Real-time frames per second display
- **Movement History**: Shows last 5 detected movements
- **Screenshot Feature**: Press 'S' to save current frame to screenshots folder
- **Smooth Detection**: Position smoothing and movement cooldown to reduce false positives
- **Error Handling**: Clear messages for webcam issues, safe hand detection handling
- **Visual Hand Landmarks**: 21 key points drawn with connections
- **Beginner-Friendly Code**: Well-commented, easy to understand and extend

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| **Python 3.8+** | Programming language |
| **OpenCV (cv2)** | Webcam access, image processing, display |
| **MediaPipe** | Hand landmark detection (21 points) |
| **NumPy** | Numerical operations |
| **pyautogui** | Cross-platform computer control (volume, media) |
| **OS / Time / Collections** | File handling, timing, data structures |

---

## How the Project Works

1. **Webcam Capture**: Opens default camera and reads frames continuously
2. **Color Conversion**: Converts BGR (OpenCV format) to RGB (MediaPipe format)
3. **Hand Detection**: MediaPipe finds 21 hand landmarks (knuckles, fingertips, wrist)
4. **Position Tracking**: Uses the wrist (landmark 0) as reference point
5. **Position Smoothing**: Averages last 3 frames for stable tracking
6. **Movement Detection**: Compares smoothed position with previous frame
7. **Threshold & Cooldown**: Movement must exceed 25 pixels + cooldown to prevent spam
8. **Gesture Detection**: Analyzes finger extension states (tip vs PIP joint positions)
9. **Gesture Actions**: Detects deliberate holds (0.5s) for safe computer control (volume, media, screenshots)
10. **Cooldown Management**: Prevents action spam with per-gesture cooldown timers
11. **Display**: Shows landmarks, status, gesture, movement, FPS, hold progress, cooldowns, and history on screen

---

## Project Structure

```
hand movement detector/
├── hand_movement_detector.py   # Main Python script
├── hand_landmarker.task        # MediaPipe hand model (auto-downloaded)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── screenshots/                # Created automatically for saved screenshots
    ├── hand_detection_YYYYMMDD_HHMMSS.jpg   # Manual screenshots (Press 'S')
    └── gesture_screenshot_YYYYMMDD_HHMMSS.jpg  # Gesture screenshots (Hold Open Hand)
```

---

## Installation Steps for Windows

### 1. Install Python
- Download Python 3.8+ from [python.org](https://python.org)
- **Important**: Check "Add Python to PATH" during installation

### 2. Open Command Prompt
- Press `Win + R`, type `cmd`, press Enter

### 3. Navigate to Project Folder
```cmd
cd C:\Users\dell\Desktop\hand movement detector
```

### 4. Install Dependencies
```cmd
python -m pip install -r requirements.txt
```

### 5. Verify Installation
```cmd
python -c "import cv2; import mediapipe; print('OpenCV:', cv2.__version__, '| MediaPipe:', mediapipe.__version__)"
```

---

## How to Run the Project

```cmd
python hand_movement_detector.py
```

A window titled "Hand Movement Detector" will open showing your webcam feed with all UI elements.

---

## Controls

| Key | Action |
|-----|--------|
| **q** | Quit the program |
| **s** | Take screenshot (saves to `screenshots/` folder) |

---

## Gesture Controls (Hold for 0.5 seconds to activate)

| Gesture | Action | Cooldown |
|---------|--------|----------|
| **Open Hand** (hold) | Auto-screenshot | 3 seconds |
| **Thumbs Up** (hold) | Volume Up | 2 seconds |
| **Thumbs Down** (hold) | Volume Down | 2 seconds |
| **Peace Sign** (hold) | Play/Pause Media | 2 seconds |

> **Safety Features**: All gesture actions require a deliberate 0.5-second hold and have cooldown periods to prevent accidental triggers. Actions are limited to safe, non-destructive system controls (volume, media).

---

## Gesture Guide

| Gesture | How to Perform |
|---------|----------------|
| **Open Hand** | Extend all 5 fingers |
| **Fist** | Close all fingers |
| **Thumbs Up** | Extend only thumb, pointing upward |
| **Thumbs Down** | Extend only thumb, pointing downward |
| **Peace Sign** | Extend index and middle fingers, fold others |

---

## Expected Output

When running successfully, you will see:

1. **Title**: "HAND MOVEMENT DETECTOR" at top center (white)
2. **Hand Status**: 
   - Green "Hand Detected" when hand is visible
   - Red "No Hand Detected" when hand is not visible
3. **Gesture Display**: "Gesture: [Open Hand / Fist / Thumbs Up / Thumbs Down / Peace Sign / Unknown]" (yellow when detected)
4. **Movement Direction**: Shows "LEFT", "RIGHT", "UP", "DOWN" or "No Movement Detected" (cyan when active)
5. **FPS Counter**: Top-right corner showing real-time FPS
6. **Movement History**: Last 5 movements listed on left side
7. **Gesture Hold Progress**: Green progress bar when holding a gesture for action
8. **Cooldown Indicators**: Shows remaining cooldown time for screenshot/actions (top-right)
9. **Visual Elements**:
   - Green dots and lines on hand (21 landmarks)
   - Red circle at wrist position
10. **Instructions**: Full gesture control guide at bottom

---

## Screenshots

Screenshots are saved in the `screenshots/` folder with timestamped filenames:

**Manual screenshots (Press 'S'):**
```
screenshots/
├── hand_detection_20260115_143022.jpg
├── hand_detection_20260115_143045.jpg
└── ...
```

**Gesture-based screenshots (Hold Open Hand):**
```
screenshots/
├── gesture_screenshot_20260115_143100.jpg
├── gesture_screenshot_20260115_143215.jpg
└── ...
```

The folder is created automatically on first run.

---

## Error Handling

The program handles common issues gracefully:

- **Webcam not found**: Clear error message with troubleshooting tips
- **No hand detected**: Shows "No Hand Detected" status, doesn't crash
- **Missing model file**: MediaPipe will show clear error if `hand_landmarker.task` is missing
- **Permission issues**: Informative error messages

---

## Future Scope

- Add more gestures (OK sign, rock on, pointer finger)
- Detect multiple hands simultaneously
- Add click/tap detection for mouse control
- Create a simple game controlled by hand movements
- Save movement logs to a file (CSV/JSON)
- Add gesture confidence scores
- Support for different cameras (IP cameras, phone cameras via DroidCam)
- GUI with tkinter/PyQt for settings configuration

---

## Conclusion

This Hand Movement Detector demonstrates practical computer vision concepts:
- **MediaPipe integration** for ML-based hand tracking
- **OpenCV** for real-time video processing and UI
- **Coordinate geometry** for movement detection
- **State management** for gesture recognition
- **File I/O** for screenshots
- **Error handling** for robust applications

The code is intentionally kept simple, modular, and well-commented so beginners can:
- Understand every part of the pipeline
- Modify thresholds and add new gestures
- Extend for their own creative projects
- Learn best practices for real-time CV applications

---

**Made for college mini-project | Beginner Friendly | Open Source | Impressive Demo**