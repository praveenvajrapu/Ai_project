# GestureFolder – AI-Based Hand Gesture Desktop Folder Opener

[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.14%20%7C%203.15-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)](https://github.com)

**GestureFolder** is a production-quality desktop application that uses real-time webcam computer vision and machine learning to recognize hand gestures (finger counts from 0 to 10) and automatically open matching folders in a user-selected root directory using 1-based alphabetical indexing.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [Technology Stack](#3-technology-stack)
4. [Project Structure](#4-project-structure)
5. [Two Independent Gesture Systems](#5-two-independent-gesture-systems)
6. [Centralized Mode Management](#6-centralized-mode-management)
7. [Prerequisites & Python Installation](#7-prerequisites--python-installation)
8. [Virtual Environment Setup](#8-virtual-environment-setup)
9. [Dependency Installation](#9-dependency-installation)
10. [Webcam Diagnostics & Testing](#10-webcam-diagnostics--testing)
11. [Running the Desktop Application](#11-running-the-desktop-application)
12. [Sample Image Catalog & Setup](#12-sample-image-catalog--setup)
13. [Folder Configuration & Mapping Rules](#13-folder-configuration--mapping-rules)
14. [Gesture & Keyboard Reference](#14-gesture--keyboard-reference)
15. [Troubleshooting & FAQ](#15-troubleshooting--faq)
16. [Windows Executable Packaging (PyInstaller)](#16-windows-executable-packaging-pyinstaller)
17. [Automated Testing](#17-automated-testing)

---

## 1. Project Overview

GestureFolder bridges computer vision, machine learning, and operating system automation. It features **two strictly separated gesture processing systems**:

1. **System A (Folder Selection)**: Uses a trained Random Forest ML model on 126-D MediaPipe features to count fingers from 0 to 10 and select folders using 1-based alphabetical indexing.
2. **System B (Image Control)**: In Image Viewer Mode, an independent landmark geometry engine tracks two-hand distances, pinch movements, open palms, and thumbs-up gestures to zoom, pan, reset, and navigate images.

Both systems are coordinated through a centralized **ModeManager** enforcing strict command gating and neutral-state barriers across mode transitions.

### Core Architecture Highlights

- **MediaPipe Hands Tracking**: Shared single-pass 21-point hand tracking for 1 or 2 hands.
- **Biomechanical Scale & Wrist Normalization**: Scale-invariant coordinate extraction.
- **Random Forest ML Finger Classifier**: System A predicts classes 0–10 with probabilistic confidence scores (`predict_proba`).
- **Landmark-Based Image Controller**: System B manipulates images without any ML finger-count predictions.
- **Centralized ModeManager**: Gating prevents cross-mode gesture interference (`FOLDER_SELECTION`, `CONFIRMATION`, `IMAGE_VIEWER`, `CAMERA_PAUSED`, `EXIT`).
- **Neutral-State Transition**: Requires neutral fist (0) or hand removal before accepting any new action after mode switches.
- **Dynamic 1-Based Alphabetical Indexing**: Dynamically scans subdirectories in root, ignoring files.
- **Native OS Folder Launcher**: Launches folders using `os.startfile` on Windows (`open` on macOS, `xdg-open` on Linux).

---

## 2. Key Features

- **Strict System Separation**: ML finger counting never controls images; landmark geometry never opens folders.
- **Two-Hand Support (0–10 Fingers)**: Single-hand gestures (1–5) and two-hand combinations (6–10).
- **Interactive Image Viewer Mode**:
  - **Swipe Left**: Show previous image in the folder.
  - **Swipe Right**: Show next image in the folder.
  - **Two-hand spread**: Zoom In (up to 5.0x, aspect ratio strictly preserved).
  - **Two-hand pinch together**: Zoom Out (down to 0.5x).
  - **One-hand pinch & move**: Pan around magnified images smoothly.
  - **Steady open palm**: Reset zoom & pan to default view.
  - **Thumbs up**: Navigate to next random image from the active folder.
- **Automatic Folder & Image Opening**: Showing a finger count from 1 to 10 locks the gesture, opens the target folder in File Explorer, and immediately displays a random image inside the main application canvas without requiring a separate button click.
- **Responsive Dark-Themed GUI**: Built with Tkinter and PIL (`#12151A` / `#1C2129`), featuring a large interactive image viewer canvas, mini picture-in-picture webcam monitor, real-time skeletal overlays, confidence metrics, animated stability progress bar, and on-screen control toolbar.
- **Background Worker Threading**: Webcam acquisition and gesture evaluation run on a dedicated thread to ensure zero UI lag.
- **Safety Barriers**: Configurable automatic opening delay, neutral-hand release barrier, swipe velocity cooldowns, and optional confirmation dialogs.
- **Standalone Windows Executable**: Bundled with all models, sample folders, and assets via PyInstaller.

---

## 3. Technology Stack

| Technology | Purpose |
| :--- | :--- |
| **Python** | Application core (3.11, 3.12, 3.14, 3.15 compatible) |
| **OpenCV (`opencv-python`)** | Webcam capture, image preprocessing, and HUD rendering |
| **MediaPipe (`mediapipe`)** | High-precision 21-point hand landmark tracking |
| **NumPy (`numpy`)** | Vectorized array operations and normalization |
| **Scikit-Learn (`scikit-learn`)** | Machine Learning model training, evaluation, and inference |
| **Joblib (`joblib`)** | High-efficiency model serialization and loading |
| **Pillow (`pillow`)** | Image conversion, image viewer transforms, and UI rendering |
| **Tkinter** | Native desktop graphical user interface |
| **PyInstaller (`pyinstaller`)** | Standalone Windows `.exe` packaging |

---

## 4. Project Structure

```
GestureFolder/
│
├── main_app.py                 # Main Tkinter desktop application entry point
├── collect_data.py             # Interactive webcam dataset collection tool
├── train_model.py              # ML training, evaluation, and serialization pipeline
├── requirements.txt            # Python dependencies
├── config.json                 # Persistent configuration settings
├── gesture_model.pkl           # Trained Random Forest classifier model
├── hand_landmarker.task        # MediaPipe landmark model asset
├── icon.ico                    # Multi-resolution Windows application icon
├── GestureFolder.spec          # PyInstaller Windows packaging specification
├── README.md                   # Complete documentation
│
├── dataset/
│   └── gesture_data.csv        # Hand landmark dataset (classes 0-10, 1,320 samples)
│
├── SampleFolders/              # Pre-configured sample demo folders with images
│   ├── 01_Documents/           # preview_1.png, preview_2.png
│   ├── 02_Projects/
│   ├── 03_Designs/
│   ├── 04_Finances/
│   ├── 05_Photos/
│   ├── 06_Music/
│   ├── 07_Videos/
│   ├── 08_Reports/
│   ├── 09_Archives/
│   └── 10_Backups/
│
├── assets/
│   └── application_logo.png    # High-resolution application logo
│
├── models/
│   ├── gesture_model.pkl       # Backup model archive
│   ├── model_metadata.json     # Model training metadata & evaluation metrics
│   └── hand_landmarker.task    # Backup MediaPipe model asset
│
├── scripts/
│   └── generate_seed_dataset.py# Biomechanical seed dataset generator
│
├── tests/
│   ├── run_all_tests.py        # Master test suite runner (35 tests)
│   ├── test_mode_separation.py # Tests for 12 strict mode separation scenarios
│   ├── test_folder_manager.py  # Tests for folder sorting and 1-based indexing
│   ├── test_feature_extractor.py # Tests for landmark features and dimensions
│   ├── test_stability_manager.py # Tests for anti-jitter and neutral gating
│   ├── test_system_launcher.py # Tests for OS folder launcher error handling
│   └── test_confirmation_dialog.py # Tests for modal Yes/Cancel behavior
│
└── utils/
    ├── __init__.py             # Utilities package exports
    ├── mode_manager.py         # Centralized mode & state gating manager
    ├── image_gesture_controller.py # Landmark-based image gesture engine
    ├── image_viewer.py         # Image transform & rendering engine (Zoom/Pan)
    ├── hand_detector.py        # MediaPipe hands tracking wrapper
    ├── feature_extractor.py    # 126-D landmark normalization engine
    ├── gesture_classifier.py   # Joblib Random Forest inference wrapper
    ├── stability_manager.py    # Anti-jitter & temporal hold manager
    ├── folder_manager.py       # Dynamic directory indexing engine
    ├── system_launcher.py      # Cross-platform OS folder launcher
    └── resource_utils.py       # PyInstaller / local path resolver
```

---

## 5. Two Independent Gesture Systems

### System A: Folder Selection (ML Classifier)
- **Active Mode**: `FOLDER_SELECTION`
- **Methodology**: 126 normalized landmark coordinates $\rightarrow$ `RandomForestClassifier` $\rightarrow$ `predict_proba()` $\rightarrow$ `StabilityManager` (1.5s hold, 15 frames, $\ge 80\%$ confidence).
- **Target**: Resolves detected finger count (1–10) to 1-based alphabetical folders.
- **Neutral**: Class 0 (fist) is strictly idle.

### System B: Image Control (Landmark Geometry)
- **Active Mode**: `IMAGE_VIEWER`
- **Methodology**: Evaluates 2D/3D Euclidean landmark distances directly without ML inference:
  - **Two-Hand Zoom In**: Distance between wrists increasing ($\Delta d > 0.012$).
  - **Two-Hand Zoom Out**: Distance between wrists decreasing ($\Delta d < -0.012$).
  - **Pinch & Pan**: Thumb tip (4) and Index tip (8) distance $< 0.38 \times \text{scale}$; tracks midpoint movement $(\Delta x, \Delta y)$ to pan.
  - **Open Palm Reset**: All 5 fingers extended outward for $0.35$s $\rightarrow$ Resets zoom to 1.0 and pan to $(0, 0)$.
  - **Thumbs Up**: Thumb extended upward, other 4 fingers curled for $0.25$s $\rightarrow$ Loads next random image (1.2s cooldown).

---

## 6. Centralized Mode Management

State transitions are governed by `ModeManager`:
- `FOLDER_SELECTION`: Enables System A; disables image manipulation commands.
- `CONFIRMATION`: Gating pauses all gesture commands while modal dialog is visible.
- `IMAGE_VIEWER`: Enables System B; disables ML folder selection and folder opening.
- `CAMERA_PAUSED`: Pauses gesture processing.
- `EXIT`: Releases camera and worker threads safely.

**Neutral-State Transition**:
Whenever transitioning between modes (e.g. confirming folder into `IMAGE_VIEWER`, or returning to `FOLDER_SELECTION`), a neutral hand state (closed fist / class 0) or hand removal is strictly enforced before any new command can be issued.

---

## 5. Prerequisites & Python Installation

### Prerequisites
- Windows 10 or 11 (64-bit).
- Built-in or external USB webcam.
- Python 3.11+ installed and added to your system `PATH`.

To verify your Python installation, open **PowerShell** and execute:

```powershell
python --version
```

---

## 6. Virtual Environment Setup

Create and activate an isolated Python virtual environment:

```powershell
# Navigate to the project root directory
cd c:\Users\prave\OneDrive\Desktop\Ai_project

# Create a virtual environment named 'venv'
python -m venv venv

# Activate the virtual environment in PowerShell
.\venv\Scripts\Activate.ps1
```

> **Note**: If PowerShell shows an `Execution_Policies` restriction, run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

---

## 7. Dependency Installation

Install all required dependencies using `pip`:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 8. Webcam Diagnostics & Testing

To verify that your webcam is recognized and OpenCV can read video frames:

```powershell
python -u -c "import cv2; cap = cv2.VideoCapture(0); print('Camera Open:', cap.isOpened()); cap.release()"
```

If multiple cameras are connected (e.g., integrated webcam + external USB webcam), you can change `camera_index` in `config.json` or through the in-app Settings dialog.

---

## 9. Dataset Collection Pipeline

GestureFolder includes an interactive webcam collection application: `collect_data.py`.

### How to Run

```powershell
python -u collect_data.py
```

### Controls

| Key | Action |
| :---: | :--- |
| `0` – `9` | Select finger count class 0 through 9 |
| `T` | Select finger count class 10 |
| `SPACE` | Toggle continuous recording mode on/off for selected class |
| `S` | Capture a single sample |
| `Q` / `ESC` | Save and exit |

### Collection Guidelines

- **Class 0**: Closed fist (0 fingers extended).
- **Classes 1–5**: Extended fingers on a single hand (e.g., 1 = Index, 2 = Index + Middle, 5 = Open Hand).
- **Classes 6–10**: Two-hand combinations (e.g., 6 = 5+1, 7 = 5+2, 10 = 5+5).
- Vary distance from camera (30 cm to 100 cm), angle, and lighting conditions.
- Samples are saved to `dataset/gesture_data.csv` with session IDs to prevent frame leakage during training.

---

## 10. Model Training & Evaluation

Train the RandomForest classifier on the collected dataset:

```powershell
python -u train_model.py --dataset dataset/gesture_data.csv --output gesture_model.pkl
```

### Training Pipeline Steps

1. Validates `dataset/gesture_data.csv` for missing, corrupted, or NaN values.
2. Extracts the 126 normalized features and target labels.
3. Performs **Session-Aware Group Split** (`GroupShuffleSplit`) to prevent frame leakage between adjacent webcam frames.
4. Trains a `RandomForestClassifier` (`n_estimators=150`, `max_depth=25`, `class_weight='balanced'`).
5. Evaluates and outputs:
   - Overall Accuracy
   - Macro & Weighted Precision
   - Macro & Weighted Recall
   - Macro & Weighted F1-Score
   - Per-class Classification Report
   - Full Confusion Matrix
6. Serializes model payload to `gesture_model.pkl` and `models/gesture_model.pkl`.
7. Exports human-readable metadata to `models/model_metadata.json`.

---

## 11. Running the Desktop Application

Launch the main GestureFolder desktop application:

```powershell
python -u main_app.py
```

### Quick Start Workflow

1. The application window opens with dark-theme styling and automatically maps the bundled `SampleFolders/` (10 folders populated with attractive bird, wildlife, and human portrait photographs).
2. Click **"Start Detection"** to activate the webcam.
   > **Live Camera View**: The webcam video feed remains **actively visible on screen** in real time, displaying the user's face, hands, and movements naturally with responsive MediaPipe hand skeletal overlays.
3. Show your hand gesture into the webcam (e.g. 5 fingers for `05_Photos`).
4. Hold your hand steady for **1.5 seconds**. The stability progress bar will fill up green.
5. When stability locks:
   - The selected photograph opens **directly inside GestureFolder** in a structured split-screen layout.
   - **Windows File Explorer never opens**.
   - No external photo viewer or file browser is launched.
6. **Split-Screen Interface**:
   - **Left Panel (~75% Screen Width)**: Large, high-resolution photograph with aspect ratio strictly preserved, supporting zoom from 0.5x to 5.0x, smooth hand-controlled panning, and interactive navigation toolbar (`◀ Prev`, `Next ▶`, `Zoom In`, `Zoom Out`, `↺ Reset`, `🎲 Random`).
   - **Right Panel (~25% Screen Width)**: Dedicated **`LIVE CAMERA`** panel (with bright green `ACTIVE` status badge) displaying continuous live webcam video with natural face/hands and hand skeleton tracking, current gesture card (`Two-Hand Zoom`, `Pinch & Pan`, etc.), photograph metadata card, and gesture controls guide.
7. Control the photograph seamlessly using hand gestures:
   - **Swipe Right**: Next photograph in folder.
   - **Swipe Left**: Previous photograph in folder.
   - **Spread two hands**: Zoom In (up to 5.0x, aspect ratio strictly preserved).
   - **Bring two hands closer**: Zoom Out (down to 0.5x).
   - **Pinch & drag**: Pan smoothly across magnified image.
   - **Open palm (steady)**: Reset zoom to 1.0x and center position.
   - **Thumbs up (steady)**: Another random photograph from folder.
8. Press **`Escape`** to exit full-screen mode, or press **`Backspace`**, **`B`**, or **`F`** to return directly to folder selection.

---

## 12. Sample Image Catalog & Setup

The sample dataset includes legally reusable, high-quality photographs:

| Folder Index | Folder Name | Content Category | Sample Photographs |
| :---: | :--- | :--- | :--- |
| **1** | `01_Documents` | Birds | Common Kingfisher, Hummingbird in Flight |
| **2** | `02_Projects` | Wildlife | Bengal Tiger, Snow Leopard |
| **3** | `03_Designs` | Human Portraits | Studio Portrait, Candid Golden Hour Smile |
| **4** | `04_Finances` | Birds | American Bald Eagle, Barn Owl |
| **5** | `05_Photos` | Wildlife | African Elephant, Sea Turtle on Reef |
| **6** | `06_Music` | Human Portraits | Acoustic Guitarist, Elderly Wisdom Portrait |
| **7** | `07_Videos` | Birds | Scarlet Macaw, Keel-Billed Toucan |
| **8** | `08_Reports` | Wildlife | Savannah Lion King, Cheetah on Lookout |
| **9** | `09_Archives` | Human Portraits | Ceramic Artisan, Expressive Youth Portrait |
| **10** | `10_Backups` | Arctic Wildlife | Polar Bear on Ice, Emperor Penguin |

### Setting Up or Refreshing Photographs

You can refresh or set up the photograph dataset using the included setup script:
```powershell
python -u scripts/setup_sample_images.py
```
- If online, it downloads CC0 photographs from verified public sources.
- If run with `--offline`, it generates photorealistic landscape and portrait artwork with atmospheric lighting gradients.

### Adding Your Own Photographs Manually

To use your own photographs:
1. Open any subfolder inside `SampleFolders/` (e.g., `SampleFolders/05_Photos`).
2. Copy your desired photos (`.jpg`, `.jpeg`, `.png`, or `.webp`) into the folder.
3. GestureFolder will automatically discover, index, and navigate them in alphabetical order.

---

## 13. Folder Configuration & Mapping Rules

### Directory Scanning Rules
- Only **immediate subdirectories** are scanned. Files (`.txt`, `.pdf`, etc.) are ignored.
- Folders are sorted **alphabetically (case-insensitive)**.
- Folders are indexed using **1-based indexing**:
  - `1` $\rightarrow$ 1st folder alphabetically
  - `2` $\rightarrow$ 2nd folder alphabetically
  - `5` $\rightarrow$ 5th folder alphabetically
  - `10` $\rightarrow$ 10th folder alphabetically
- If the detected number exceeds available folders (e.g., detected 7 but only 4 folders exist), the application displays:
  `"Only [X] folders available in directory."` and will not open any folder.

### Configuration (`config.json`)

```json
{
    "root_folder": "SampleFolders",
    "confidence_threshold": 0.80,
    "hold_seconds": 1.5,
    "hold_frames": 15,
    "max_hands": 2,
    "camera_index": 0,
    "model_path": "gesture_model.pkl",
    "auto_open": true,
    "auto_open_delay": 0.4,
    "swipe_min_distance": 0.10,
    "swipe_cooldown": 0.8,
    "zoom_sensitivity": 2.0,
    "pan_sensitivity": 800.0,
    "gesture_cooldown": 1.0,
    "neutral_release_time": 0.3,
    "fullscreen_on_open": true
}
```

---

## 14. Gesture & Keyboard Reference

### System A: Folder Selection Gestures (Machine Learning)

| Gesture Class | Finger Pose Description | Action / Target Folder |
| :---: | :--- | :--- |
| **0** | Closed fist (0 extended fingers) | **Neutral State** (resets selection lock; no action) |
| **1** | 1 finger (Index) | 1st folder alphabetically |
| **2** | 2 fingers (Index + Middle) | 2nd folder alphabetically |
| **3** | 3 fingers (Index + Middle + Ring) | 3rd folder alphabetically |
| **4** | 4 fingers (Four fingers without thumb) | 4th folder alphabetically |
| **5** | 5 fingers (Full open hand) | 5th folder alphabetically |
| **6** | 6 fingers (5 on one hand + 1 on second hand) | 6th folder alphabetically |
| **7** | 7 fingers (5 on one hand + 2 on second hand) | 7th folder alphabetically |
| **8** | 8 fingers (5 on one hand + 3 on second hand) | 8th folder alphabetically |
| **9** | 9 fingers (5 on one hand + 4 on second hand) | 9th folder alphabetically |
| **10** | 10 fingers (Both hands open, 5 + 5) | 10th folder alphabetically |

### System B: Image Viewer Controls (Landmark Movement & Geometry)

| Interaction | Hand Motion / Pose | Action |
| :---: | :--- | :--- |
| **Swipe Right** | Move hand towards right in camera view | Next photograph |
| **Swipe Left** | Move hand towards left in camera view | Previous photograph |
| **Two-Hand Zoom In** | Spread two hands further apart | Magnify image (up to 5.0x) |
| **Two-Hand Zoom Out** | Bring two hands closer together | Shrink image (down to 0.5x) |
| **Pinch & Pan** | Pinch thumb & index, move hand | Translate/pan image |
| **Open Palm Reset** | Hold open palm steady (0.35s) | Reset zoom to 1.0x & center |
| **Thumbs Up** | Steady thumbs-up gesture | Load another random photograph |
| **Closed Fist** | Curl fingers into neutral fist | Neutral release / unlock |

### Keyboard Shortcuts

| Key | Context | Action |
| :---: | :--- | :--- |
| **`Escape`** | Full-Screen Mode | Exit full-screen mode (or return to folder selection) |
| **`Backspace` / `B` / `F`** | Image Viewer Mode | Return directly to Folder Selection mode |
| **`F11`** | Any Mode | Toggle Full-Screen view |
| **`Left` / `Right` Arrow** | Image Viewer Mode | Previous / Next photograph |
| **`+` / `-` or `Up` / `Down`** | Image Viewer Mode | Zoom In / Zoom Out |
| **`R` or `0`** | Image Viewer Mode | Reset zoom to 1.0x and center position |
| **`Space`** | Image Viewer Mode | Load random photograph from current folder |

---

## 15. Troubleshooting & FAQ

### 1. Camera Error: "Failed to open webcam"
- Verify that your webcam is not in use by another application (Zoom, Teams, etc.).
- In Windows Settings $\rightarrow$ Privacy & Security $\rightarrow$ Camera, make sure **"Let desktop apps access your camera"** is enabled.
- If using an external USB webcam, open Settings in GestureFolder and try `Camera Index: 1`.

### 2. Is My Camera Video or Face Recorded?
- **No**. The camera video and user's face are **completely hidden** and never rendered or stored. MediaPipe processes hand landmarks directly in volatile RAM, and frames are immediately discarded.

### 3. Jitter / False Triggers
- Ensure adequate lighting so hand landmarks are detected cleanly.
- Increase `Hold Duration` to `2.0` seconds or `Confidence Threshold` to `0.85` in Settings.

---

## 16. Windows Executable Packaging (PyInstaller)

To build a standalone Windows `.exe` that bundles the model, assets, sample photos, and dependencies:

```powershell
pyinstaller GestureFolder.spec
```

The resulting standalone executable will be located in:
`dist/GestureFolder.exe`

---

## 17. Automated Testing

To run the complete automated test suite (covering all 21 architectural and functional testing scenarios):

```powershell
python -u tests/run_all_tests.py
```

Expected output:
```
TOTAL TESTS RUN: 44
SUCCESSES:      44
FAILURES:       0
ERRORS:         0
```

---

## License

This project is licensed under the MIT License.
