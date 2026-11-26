"""
GestureFolder – AI-Based Hand Gesture Folder Opener & Image Controller.

Main desktop application featuring two strictly separated gesture systems:
1. System A: FOLDER SELECTION – MediaPipe + 126-D features + RandomForest ML model.
   - Automatically opens matched folder and displays a random image.
2. System B: IMAGE VIEWER – Landmark-based geometry and movement tracking:
   - Swipe Left -> Previous Image
   - Swipe Right -> Next Image
   - Two-Hand Zoom In / Zoom Out
   - One-Hand Pinch & Pan
   - Open Palm -> Reset Zoom & Pan
   - Thumbs Up -> Random Image
Centralized by ModeManager with strict neutral-state transitions.
"""

import os
import sys
import json
import time
import queue
import threading
from typing import Optional, Dict, Any, Tuple
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

# Ensure utils directory is on path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from utils.hand_detector import HandDetector, HAND_CONNECTIONS
from utils.feature_extractor import FeatureExtractor
from utils.gesture_classifier import GestureClassifier
from utils.stability_manager import StabilityManager
from utils.folder_manager import FolderManager
from utils.system_launcher import open_folder
from utils.resource_utils import get_resource_path
from utils.mode_manager import AppMode, ModeManager
from utils.image_gesture_controller import ImageGestureController
from utils.image_viewer import ImageTransformEngine


CONFIG_FILE = "config.json"
DEFAULT_CONFIG = {
    "root_folder": "SampleFolders",
    "confidence_threshold": 0.65,
    "hold_seconds": 0.5,
    "hold_frames": 5,
    "max_hands": 2,
    "camera_index": 0,
    "model_path": "gesture_model.pkl",
    "auto_open": True,
    "auto_open_delay": 0.08,
    "swipe_min_distance": 0.06,
    "swipe_cooldown": 0.35,
    "zoom_sensitivity": 2.8,
    "pan_sensitivity": 950.0,
    "gesture_cooldown": 0.4,
    "neutral_release_time": 0.15,
    "fullscreen_on_open": False,
}

# Theme Color Palette - Exact Match to Design Mockup
THEME = {
    "bg_dark": "#070B19",          # Deep midnight navy/black
    "bg_card": "#0C1024",          # Dark card container
    "bg_card_secondary": "#151B33",# Slightly lighter navy
    "accent_cyan": "#00D2FF",
    "accent_gold": "#FBBF24",
    "accent_green": "#22C55E",     # Vibrant neon green
    "accent_blue": "#2563EB",      # Cobalt blue
    "accent_purple": "#6D28D9",    # Royal purple
    "accent_teal": "#0891B2",      # Teal / Cyan
    "accent_red": "#EF4444",
    "text_primary": "#FFFFFF",
    "text_secondary": "#94A3B8",   # Soft slate gray
    "border": "#1E293B",
    "border_glow_blue": "#2563EB", # Border glow for live camera
    "border_glow_purple": "#4F46E5",# Border glow for gesture controls
}


def load_config() -> Dict[str, Any]:
    """Load configuration from config.json with fallback defaults."""
    cfg_file = CONFIG_FILE
    if not os.path.exists(cfg_file):
        bundled_cfg = get_resource_path("config.json")
        if os.path.exists(bundled_cfg):
            cfg_file = bundled_cfg
        else:
            save_config(DEFAULT_CONFIG)
            return dict(DEFAULT_CONFIG)

    try:
        with open(cfg_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            for k, v in DEFAULT_CONFIG.items():
                if k not in data:
                    data[k] = v
            return data
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_config(cfg: Dict[str, Any]) -> None:
    """Save configuration dictionary to config.json."""
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4)
    except Exception as e:
        print(f"[Config] Error saving config: {e}")


class ConfirmationModal(tk.Toplevel):
    """
    Optional modal confirmation dialog displayed when auto_open is disabled.
    Supports Enter for Yes and Escape for Cancel.
    """

    def __init__(
        self,
        parent: tk.Tk,
        detected_number: int,
        folder_name: str,
        folder_path: str,
        on_confirm,
        on_cancel,
    ):
        super().__init__(parent)
        self.on_confirm = on_confirm
        self.on_cancel = on_cancel
        self.result = False

        self.title("GestureFolder – Confirmation")
        self.configure(bg=THEME["bg_dark"])
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.geometry("480x290")
        self.update_idletasks()
        px = parent.winfo_x() + (parent.winfo_width() // 2) - 240
        py = parent.winfo_y() + (parent.winfo_height() // 2) - 145
        self.geometry(f"+{max(0, px)}+{max(0, py)}")

        container = tk.Frame(self, bg=THEME["bg_card"], bd=1, relief="solid")
        container.pack(fill="both", expand=True, padx=12, pady=12)

        tk.Label(
            container,
            text="GESTURE CONFIRMATION",
            font=("Segoe UI", 12, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_card"],
        ).pack(pady=(14, 4))

        tk.Label(
            container,
            text=f"Detected Number: {detected_number}",
            font=("Segoe UI", 14, "bold"),
            fg=THEME["accent_gold"],
            bg=THEME["bg_card"],
        ).pack(pady=4)

        tk.Label(
            container,
            text=f"Open folder '{folder_name}'?",
            font=("Segoe UI", 12),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            wraplength=420,
        ).pack(pady=4)

        tk.Label(
            container,
            text=folder_path,
            font=("Segoe UI", 8),
            fg=THEME["text_secondary"],
            bg=THEME["bg_card"],
            wraplength=420,
        ).pack(pady=(0, 12))

        btn_row = tk.Frame(container, bg=THEME["bg_card"])
        btn_row.pack(pady=8)

        btn_yes = tk.Button(
            btn_row,
            text="YES – Open Folder (Enter)",
            font=("Segoe UI", 10, "bold"),
            bg=THEME["accent_green"],
            fg="#000000",
            activebackground="#00C853",
            activeforeground="#000000",
            padx=16,
            pady=6,
            relief="flat",
            cursor="hand2",
            command=self._confirm,
        )
        btn_yes.pack(side="left", padx=10)

        btn_cancel = tk.Button(
            btn_row,
            text="CANCEL (Esc)",
            font=("Segoe UI", 10),
            bg=THEME["bg_card_secondary"],
            fg=THEME["text_primary"],
            activebackground=THEME["border"],
            activeforeground=THEME["text_primary"],
            padx=16,
            pady=6,
            relief="flat",
            cursor="hand2",
            command=self._cancel,
        )
        btn_cancel.pack(side="left", padx=10)

        self.bind("<Return>", lambda e: self._confirm())
        self.bind("<Escape>", lambda e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        btn_yes.focus_set()

    def _confirm(self):
        self.result = True
        self.destroy()
        if self.on_confirm:
            self.on_confirm()

    def _cancel(self):
        self.result = False
        self.destroy()
        if self.on_cancel:
            self.on_cancel()


class SettingsModal(tk.Toplevel):
    """Settings modal allowing configuration adjustment."""

    def __init__(self, parent: tk.Tk, config: Dict[str, Any], on_save):
        super().__init__(parent)
        self.config = dict(config)
        self.on_save = on_save

        self.title("GestureFolder – Settings")
        self.configure(bg=THEME["bg_dark"])
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.geometry("490x510")
        self.update_idletasks()
        px = parent.winfo_x() + (parent.winfo_width() // 2) - 245
        py = parent.winfo_y() + (parent.winfo_height() // 2) - 255
        self.geometry(f"+{max(0, px)}+{max(0, py)}")

        container = tk.Frame(self, bg=THEME["bg_card"], bd=1, relief="solid")
        container.pack(fill="both", expand=True, padx=14, pady=14)

        tk.Label(
            container,
            text="APPLICATION SETTINGS",
            font=("Segoe UI", 12, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_card"],
        ).pack(pady=(8, 12))

        form_frame = tk.Frame(container, bg=THEME["bg_card"])
        form_frame.pack(fill="x", padx=16)

        # 1. Auto Open
        tk.Label(
            form_frame,
            text="Auto Open Matched Folder & Images:",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        ).grid(row=0, column=0, sticky="w", pady=4)
        self.var_auto_open = tk.BooleanVar(value=bool(self.config.get("auto_open", True)))
        chk_auto = tk.Checkbutton(
            form_frame,
            variable=self.var_auto_open,
            bg=THEME["bg_card"],
            activebackground=THEME["bg_card"],
            selectcolor="#111317",
        )
        chk_auto.grid(row=0, column=1, sticky="e", pady=4)

        # 2. Confidence Threshold
        tk.Label(
            form_frame,
            text="Confidence Threshold (0.50 - 0.99):",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        ).grid(row=1, column=0, sticky="w", pady=4)
        self.ent_conf = tk.Entry(form_frame, font=("Segoe UI", 9), width=12)
        self.ent_conf.insert(0, str(self.config.get("confidence_threshold", 0.65)))
        self.ent_conf.grid(row=1, column=1, sticky="e", pady=4)

        # 3. Hold Seconds
        tk.Label(
            form_frame,
            text="Hold Duration (seconds):",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        ).grid(row=2, column=0, sticky="w", pady=4)
        self.ent_hold = tk.Entry(form_frame, font=("Segoe UI", 9), width=12)
        self.ent_hold.insert(0, str(self.config.get("hold_seconds", 0.5)))
        self.ent_hold.grid(row=2, column=1, sticky="e", pady=4)

        # 4. Swipe Sensitivity (Min Distance)
        tk.Label(
            form_frame,
            text="Swipe Min Distance (0.05 - 0.30):",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        ).grid(row=3, column=0, sticky="w", pady=4)
        self.ent_swipe_dist = tk.Entry(form_frame, font=("Segoe UI", 9), width=12)
        self.ent_swipe_dist.insert(0, str(self.config.get("swipe_min_distance", 0.06)))
        self.ent_swipe_dist.grid(row=3, column=1, sticky="e", pady=4)

        # 5. Swipe Cooldown
        tk.Label(
            form_frame,
            text="Swipe Cooldown (seconds):",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        ).grid(row=4, column=0, sticky="w", pady=4)
        self.ent_swipe_cool = tk.Entry(form_frame, font=("Segoe UI", 9), width=12)
        self.ent_swipe_cool.insert(0, str(self.config.get("swipe_cooldown", 0.35)))
        self.ent_swipe_cool.grid(row=4, column=1, sticky="e", pady=4)

        # 6. Zoom Sensitivity
        tk.Label(
            form_frame,
            text="Zoom Sensitivity (1.0 - 5.0):",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        ).grid(row=5, column=0, sticky="w", pady=4)
        self.ent_zoom = tk.Entry(form_frame, font=("Segoe UI", 9), width=12)
        self.ent_zoom.insert(0, str(self.config.get("zoom_sensitivity", 2.8)))
        self.ent_zoom.grid(row=5, column=1, sticky="e", pady=4)

        # 7. Camera Index
        tk.Label(
            form_frame,
            text="Camera Index:",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        ).grid(row=6, column=0, sticky="w", pady=4)
        self.ent_cam = tk.Entry(form_frame, font=("Segoe UI", 9), width=12)
        self.ent_cam.insert(0, str(self.config.get("camera_index", 0)))
        self.ent_cam.grid(row=6, column=1, sticky="e", pady=4)

        # 8. Model Path
        tk.Label(
            form_frame,
            text="Model Path:",
            font=("Segoe UI", 9),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
        ).grid(row=7, column=0, sticky="w", pady=4)
        self.ent_model = tk.Entry(form_frame, font=("Segoe UI", 9), width=18)
        self.ent_model.insert(0, str(self.config.get("model_path", "gesture_model.pkl")))
        self.ent_model.grid(row=7, column=1, sticky="e", pady=4)

        btn_frame = tk.Frame(container, bg=THEME["bg_card"])
        btn_frame.pack(pady=16)

        tk.Button(
            btn_frame,
            text="Save Settings",
            font=("Segoe UI", 10, "bold"),
            bg=THEME["accent_cyan"],
            fg="#000000",
            padx=14,
            pady=5,
            relief="flat",
            command=self._save,
        ).pack(side="left", padx=8)

        tk.Button(
            btn_frame,
            text="Cancel",
            font=("Segoe UI", 10),
            bg=THEME["bg_card_secondary"],
            fg=THEME["text_primary"],
            padx=14,
            pady=5,
            relief="flat",
            command=self.destroy,
        ).pack(side="left", padx=8)

    def _save(self):
        try:
            conf = float(self.ent_conf.get())
            if not (0.1 <= conf <= 0.99):
                raise ValueError("Confidence must be between 0.10 and 0.99")
            hold_sec = float(self.ent_hold.get())
            if hold_sec < 0.2:
                raise ValueError("Hold seconds must be at least 0.2s")
            swipe_dist = float(self.ent_swipe_dist.get())
            swipe_cool = float(self.ent_swipe_cool.get())
            zoom_sens = float(self.ent_zoom.get())
            cam_idx = int(self.ent_cam.get())
            model_path = self.ent_model.get().strip()

            self.config["auto_open"] = self.var_auto_open.get()
            self.config["confidence_threshold"] = conf
            self.config["hold_seconds"] = hold_sec
            self.config["swipe_min_distance"] = swipe_dist
            self.config["swipe_cooldown"] = swipe_cool
            self.config["zoom_sensitivity"] = zoom_sens
            self.config["camera_index"] = cam_idx
            self.config["model_path"] = model_path

            save_config(self.config)
            self.destroy()
            if self.on_save:
                self.on_save(self.config)

        except Exception as e:
            messagebox.showerror("Invalid Input", str(e), parent=self)


class GestureFolderApp:
    """
    Main Desktop Application Class for GestureFolder.
    Orchestrates System A (ML Folder Selection) and System B (Image Gesture Control).
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("GestureFolder – AI Hand Gesture Folder Opener & Image Controller")
        self.root.geometry("1160x780")
        self.root.minsize(1020, 700)
        self.root.configure(bg=THEME["bg_dark"])

        icon_path = get_resource_path("icon.ico")
        if os.path.exists(icon_path):
            try:
                self.root.iconbitmap(icon_path)
            except Exception:
                pass

        self.config = load_config()

        # Resolve initial root folder (SampleFolders default)
        root_dir = self.config.get("root_folder", "")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        sample_candidates = [
            os.path.join(script_dir, "SampleFolders"),
            os.path.abspath("SampleFolders"),
            get_resource_path("SampleFolders"),
        ]

        if not root_dir or not os.path.exists(root_dir) or not os.path.isdir(root_dir):
            for candidate in sample_candidates:
                if os.path.exists(candidate) and os.path.isdir(candidate):
                    root_dir = os.path.abspath(candidate)
                    self.config["root_folder"] = root_dir
                    save_config(self.config)
                    break
        elif not os.path.isabs(root_dir):
            if os.path.exists(os.path.abspath(root_dir)):
                root_dir = os.path.abspath(root_dir)
            elif os.path.exists(os.path.join(script_dir, root_dir)):
                root_dir = os.path.abspath(os.path.join(script_dir, root_dir))
            elif os.path.exists(get_resource_path(root_dir)):
                root_dir = get_resource_path(root_dir)
            self.config["root_folder"] = root_dir
            save_config(self.config)

        # -------------------------------------------------------------
        # SYSTEM A: FOLDER SELECTION SUBSYSTEMS (ML)
        # -------------------------------------------------------------
        self.folder_manager = FolderManager(root_dir)
        self.classifier = GestureClassifier(self.config.get("model_path", "gesture_model.pkl"))
        self.stability_manager = StabilityManager(
            hold_seconds=self.config.get("hold_seconds", 0.5),
            hold_frames=self.config.get("hold_frames", 5),
            confidence_threshold=self.config.get("confidence_threshold", 0.65),
        )

        # -------------------------------------------------------------
        # SYSTEM B: IMAGE VIEWER SUBSYSTEMS (Landmarks)
        # -------------------------------------------------------------
        self.image_controller = ImageGestureController(
            swipe_min_distance=self.config.get("swipe_min_distance", 0.06),
            swipe_cooldown=self.config.get("swipe_cooldown", 0.35),
            zoom_sensitivity=self.config.get("zoom_sensitivity", 2.8),
            pan_sensitivity=self.config.get("pan_sensitivity", 950.0),
            discrete_cooldown=self.config.get("gesture_cooldown", 0.4),
            neutral_release_time=self.config.get("neutral_release_time", 0.15),
        )
        self.image_engine = ImageTransformEngine()

        # -------------------------------------------------------------
        # CENTRAL MODE MANAGER
        # -------------------------------------------------------------
        self.mode_manager = ModeManager(AppMode.FOLDER_SELECTION)

        # Shared tracking & thread state
        self.hand_detector: Optional[HandDetector] = None
        self.is_detecting = False
        self.capture_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.frame_queue = queue.Queue(maxsize=2)
        self.is_dialog_open = False
        self.active_folder_path: str = ""
        self.active_folder_name: str = ""
        self.active_folder_index: int = 0
        self.is_fullscreen: bool = False
        self.overlay_hide_job: Optional[str] = None

        # Build UI layout
        self._build_ui()

        # Keyboard Navigation & Shortcuts
        self._bind_shortcuts()

        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_exit)

        # Update initial folder preview
        self._update_folder_list_view()

    def _bind_shortcuts(self):
        """Register keyboard shortcuts for full-screen navigation and folder exit."""
        self.root.bind("<Escape>", self._on_escape_pressed)
        self.root.bind("<F11>", self.toggle_fullscreen)
        self.root.bind("<BackSpace>", lambda e: self.exit_image_viewer())
        self.root.bind("<b>", lambda e: self.exit_image_viewer())
        self.root.bind("<B>", lambda e: self.exit_image_viewer())
        self.root.bind("<f>", lambda e: self.exit_image_viewer() if not self.is_fullscreen else self.toggle_fullscreen())
        self.root.bind("<F>", lambda e: self.exit_image_viewer() if not self.is_fullscreen else self.toggle_fullscreen())
        self.root.bind("<Left>", lambda e: self._prev_image())
        self.root.bind("<Right>", lambda e: self._next_image())
        self.root.bind("<plus>", lambda e: self._zoom_in())
        self.root.bind("<equal>", lambda e: self._zoom_in())
        self.root.bind("<minus>", lambda e: self._zoom_out())
        self.root.bind("<Up>", lambda e: self._zoom_in())
        self.root.bind("<Down>", lambda e: self._zoom_out())
        self.root.bind("<r>", lambda e: self._reset_view())
        self.root.bind("<R>", lambda e: self._reset_view())
        self.root.bind("<space>", lambda e: self._random_image())

    def _build_ui(self):
        """Construct the complete Tkinter desktop GUI supporting both modes."""
        # Top Header Bar - Exact match to reference design
        self.header = tk.Frame(self.root, bg=THEME["bg_dark"], height=56)
        self.header.pack(fill="x", side="top", padx=14, pady=(8, 4))

        title_box = tk.Frame(self.header, bg=THEME["bg_dark"])
        title_box.pack(side="left", padx=4, pady=2)

        # Multicolored Hand Icon from Reference Image
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "gesture_hand_icon.png")
        if os.path.exists(icon_path):
            try:
                self.icon_img = ImageTk.PhotoImage(Image.open(icon_path))
                self.lbl_hand_icon = tk.Label(title_box, image=self.icon_img, bg=THEME["bg_dark"], bd=0)
                self.lbl_hand_icon.pack(side="left", padx=(0, 10))
            except Exception:
                pass

        text_box = tk.Frame(title_box, bg=THEME["bg_dark"])
        text_box.pack(side="left")

        self.lbl_app_title = tk.Label(
            text_box,
            text="GestureFolder",
            font=("Segoe UI", 16, "bold"),
            fg="#FFFFFF",
            bg=THEME["bg_dark"],
        )
        self.lbl_app_title.pack(anchor="w")

        self.lbl_app_subtitle = tk.Label(
            text_box,
            text="Control Images with Your Hand Gestures",
            font=("Segoe UI", 9),
            fg="#94A3B8",
            bg=THEME["bg_dark"],
        )
        self.lbl_app_subtitle.pack(anchor="w")

        # Mode Badge & Camera indicator
        self.header_badge_box = tk.Frame(self.header, bg=THEME["bg_dark"])
        self.header_badge_box.pack(side="right", padx=12, pady=8)

        self.lbl_mode_badge = tk.Label(
            self.header_badge_box,
            text="  MODE: FOLDER SELECTION  ",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["accent_gold"],
            bg=THEME["bg_card"],
            bd=1,
            relief="solid",
        )
        self.lbl_mode_badge.pack(side="left", padx=(0, 10))

        self.lbl_cam_badge = tk.Label(
            self.header_badge_box,
            text="  CAMERA: STOPPED  ",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["text_secondary"],
            bg=THEME["bg_card"],
            bd=1,
            relief="solid",
        )
        self.lbl_cam_badge.pack(side="left")

        # Container Frame for Mode Views
        self.view_container = tk.Frame(self.root, bg=THEME["bg_dark"])
        self.view_container.pack(fill="both", expand=True, padx=12, pady=4)

        # -------------------------------------------------------------
        # VIEW 1: FOLDER SELECTION VIEW
        # -------------------------------------------------------------
        self.folder_selection_frame = tk.Frame(self.view_container, bg=THEME["bg_dark"])
        self.folder_selection_frame.pack(fill="both", expand=True)

        # Left Column: Live Webcam Preview Panel with Hand Tracking
        left_col = tk.Frame(self.folder_selection_frame, bg=THEME["bg_card"], width=580)
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 6), pady=0)

        # Header with LIVE CAMERA label & status badge
        cam_hdr = tk.Frame(left_col, bg=THEME["bg_card"])
        cam_hdr.pack(fill="x", padx=12, pady=(8, 4))

        tk.Label(
            cam_hdr,
            text="LIVE CAMERA",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_card"],
        ).pack(side="left")

        self.lbl_fs_cam_status = tk.Label(
            cam_hdr,
            text="● ACTIVE",
            font=("Segoe UI", 8, "bold"),
            fg=THEME["accent_green"],
            bg=THEME["bg_card"],
        )
        self.lbl_fs_cam_status.pack(side="right")

        self.video_canvas = tk.Label(
            left_col,
            text="[ Live Camera Feed ]\nClick 'Start Detection' below to activate webcam\n\n(Face, hands, and movements will be visible in real time)",
            font=("Segoe UI", 11),
            fg=THEME["text_secondary"],
            bg="#0E1014",
        )
        self.video_canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.sensor_canvas = self.video_canvas

        self.lbl_status = tk.Label(
            left_col,
            text="Ready. Select folder number (1-10) with fingers.",
            font=("Segoe UI", 9),
            fg=THEME["text_secondary"],
            bg=THEME["bg_card"],
            anchor="w",
        )
        self.lbl_status.pack(fill="x", padx=12, pady=(0, 8))

        # Right Column: Dashboard
        right_col = tk.Frame(self.folder_selection_frame, bg=THEME["bg_dark"], width=420)
        right_col.pack(side="right", fill="both", padx=(6, 0), pady=0)

        # 1. Detection Card
        card_detection = tk.Frame(right_col, bg=THEME["bg_card"], bd=1, relief="solid")
        card_detection.pack(fill="x", pady=(0, 8))

        tk.Label(
            card_detection,
            text="LIVE DETECTION (ML MODEL)",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_card"],
        ).pack(anchor="w", padx=12, pady=(8, 4))

        det_inner = tk.Frame(card_detection, bg=THEME["bg_card"])
        det_inner.pack(fill="x", padx=12, pady=(0, 10))

        self.lbl_finger_count = tk.Label(
            det_inner,
            text="--",
            font=("Segoe UI", 36, "bold"),
            fg=THEME["accent_gold"],
            bg=THEME["bg_card"],
            width=5,
        )
        self.lbl_finger_count.pack(side="left", padx=(0, 12))

        det_info = tk.Frame(det_inner, bg=THEME["bg_card"])
        det_info.pack(side="left", fill="y", expand=True)

        self.lbl_confidence = tk.Label(
            det_info,
            text="Confidence: --",
            font=("Segoe UI", 10),
            fg=THEME["text_primary"],
            bg=THEME["bg_card"],
            anchor="w",
        )
        self.lbl_confidence.pack(anchor="w")

        self.lbl_hands_detected = tk.Label(
            det_info,
            text="Hands: None",
            font=("Segoe UI", 10),
            fg=THEME["text_secondary"],
            bg=THEME["bg_card"],
            anchor="w",
        )
        self.lbl_hands_detected.pack(anchor="w")

        # 2. Stability Card
        card_stability = tk.Frame(right_col, bg=THEME["bg_card"], bd=1, relief="solid")
        card_stability.pack(fill="x", pady=(0, 8))

        tk.Label(
            card_stability,
            text="GESTURE STABILITY",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_card"],
        ).pack(anchor="w", padx=12, pady=(8, 4))

        self.lbl_stability_status = tk.Label(
            card_stability,
            text="Status: Idle",
            font=("Segoe UI", 9),
            fg=THEME["text_secondary"],
            bg=THEME["bg_card"],
            anchor="w",
        )
        self.lbl_stability_status.pack(fill="x", padx=12, pady=(0, 4))

        self.progress_canvas = tk.Canvas(
            card_stability,
            height=16,
            bg="#111317",
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        self.progress_canvas.pack(fill="x", padx=12, pady=(0, 10))
        self._update_progress_bar(0.0)

        # 3. Folder Mapping Card
        card_folders = tk.Frame(right_col, bg=THEME["bg_card"], bd=1, relief="solid")
        card_folders.pack(fill="both", expand=True, pady=(0, 8))

        f_header = tk.Frame(card_folders, bg=THEME["bg_card"])
        f_header.pack(fill="x", padx=12, pady=(8, 4))

        tk.Label(
            f_header,
            text="FOLDER MAPPING",
            font=("Segoe UI", 10, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_card"],
        ).pack(side="left")

        btn_browse = tk.Button(
            f_header,
            text="Change Root...",
            font=("Segoe UI", 8),
            bg=THEME["bg_card_secondary"],
            fg=THEME["text_primary"],
            relief="flat",
            cursor="hand2",
            command=self.select_root_folder,
        )
        btn_browse.pack(side="right", padx=(4, 0))

        btn_sample = tk.Button(
            f_header,
            text="Sample Folders",
            font=("Segoe UI", 8),
            bg=THEME["bg_card_secondary"],
            fg=THEME["accent_gold"],
            relief="flat",
            cursor="hand2",
            command=self.load_sample_folders,
        )
        btn_sample.pack(side="right")

        self.lbl_root_path = tk.Label(
            card_folders,
            text="Root: (No folder selected)",
            font=("Segoe UI", 8),
            fg=THEME["text_secondary"],
            bg=THEME["bg_card"],
            anchor="w",
        )
        self.lbl_root_path.pack(fill="x", padx=12, pady=(0, 4))

        list_frame = tk.Frame(card_folders, bg=THEME["bg_card"])
        list_frame.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        self.folder_listbox = tk.Listbox(
            list_frame,
            font=("Consolas", 9),
            bg="#15181E",
            fg=THEME["text_primary"],
            selectbackground=THEME["accent_cyan"],
            selectforeground="#000000",
            bd=0,
            highlightthickness=1,
            highlightbackground=THEME["border"],
        )
        scroll = tk.Scrollbar(list_frame, orient="vertical", command=self.folder_listbox.yview)
        self.folder_listbox.config(yscrollcommand=scroll.set)

        self.folder_listbox.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.lbl_matched_folder = tk.Label(
            card_folders,
            text="Target: None",
            font=("Segoe UI", 9, "bold"),
            fg=THEME["accent_cyan"],
            bg=THEME["bg_card_secondary"],
            pady=4,
        )
        self.lbl_matched_folder.pack(fill="x", padx=12, pady=(0, 10))

        # -------------------------------------------------------------
        # VIEW 2: IMAGE VIEWER VIEW (Exact match to reference design)
        # -------------------------------------------------------------
        self.image_viewer_frame = tk.Frame(self.view_container, bg=THEME["bg_dark"])

        # Central split frame: Left (Photo + Badges) and Right (Live Camera + Gesture Guide)
        self.iv_center_frame = tk.Frame(self.image_viewer_frame, bg=THEME["bg_dark"])
        self.iv_center_frame.pack(fill="both", expand=True, side="top")

        # -------------------------------------------------------------
        # LEFT: Large Photograph Frame with Floating Badges (~74% width)
        # -------------------------------------------------------------
        self.photo_card = tk.Frame(
            self.iv_center_frame,
            bg="#080C1A",
            highlightthickness=2,
            highlightbackground="#2A344D",
            bd=0,
        )
        self.photo_card.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=(0, 6))

        # Main Photo Canvas filling the photo card
        self.image_canvas = tk.Label(
            self.photo_card,
            bg="#05070E",
            text="[ Loading Photograph... ]",
            font=("Segoe UI", 13),
            fg=THEME["text_secondary"],
        )
        self.image_canvas.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        self.image_canvas.bind("<Configure>", self._on_canvas_configure)
        self.photo_container = self.photo_card

        # FLOATING BADGE 1: Top-Left (Folder & Image info)
        self.badge_top_left = tk.Frame(
            self.photo_card,
            bg="#111827",
            highlightthickness=1,
            highlightbackground="#374151",
            bd=0,
            padx=14,
            pady=8,
        )
        self.lbl_badge_folder = tk.Label(
            self.badge_top_left,
            text="Folder: 1  |  Name: Documents",
            font=("Segoe UI", 10, "bold"),
            fg="#FFFFFF",
            bg="#111827",
        )
        self.lbl_badge_folder.pack(anchor="w")

        self.lbl_badge_image = tk.Label(
            self.badge_top_left,
            text="Image: 1 / 2",
            font=("Segoe UI", 10, "bold"),
            fg="#E2E8F0",
            bg="#111827",
        )
        self.lbl_badge_image.pack(anchor="w")
        self.badge_top_left.place(x=16, y=16)

        # FLOATING BADGE 2: Top-Right (Zoom indicator)
        self.badge_top_right = tk.Frame(
            self.photo_card,
            bg="#111827",
            highlightthickness=1,
            highlightbackground="#374151",
            bd=0,
            padx=14,
            pady=8,
        )
        self.lbl_badge_zoom = tk.Label(
            self.badge_top_right,
            text="🔍 Zoom: 100%",
            font=("Segoe UI", 10, "bold"),
            fg="#FFFFFF",
            bg="#111827",
        )
        self.lbl_badge_zoom.pack()
        self.badge_top_right.place(relx=1.0, x=-16, y=16, anchor="ne")

        # FLOATING BADGE 3: Bottom-Left (Status & Last Gesture)
        self.badge_bottom_left = tk.Frame(
            self.photo_card,
            bg="#111827",
            highlightthickness=1,
            highlightbackground="#374151",
            bd=0,
            padx=14,
            pady=8,
        )
        self.lbl_badge_check = tk.Label(
            self.badge_bottom_left,
            text="✔",
            font=("Segoe UI", 10, "bold"),
            fg="#22C55E",
            bg="#111827",
        )
        self.lbl_badge_check.pack(side="left", padx=(0, 8))

        self.lbl_badge_status = tk.Label(
            self.badge_bottom_left,
            text="Swipe Left/Right : Previous/Next Image",
            font=("Segoe UI", 9, "bold"),
            fg="#FFFFFF",
            bg="#111827",
        )
        self.lbl_badge_status.pack(side="left")
        self.badge_bottom_left.place(x=16, rely=1.0, y=-16, anchor="sw")

        # Backward compatibility aliases
        self.iv_left_frame = self.photo_card
        self.lbl_iv_header_info = None
        self.lbl_hud_title = self.lbl_badge_folder
        self.lbl_iv_gesture = self.lbl_badge_status
        self.lbl_iv_gesture_status = self.lbl_badge_status
        self.lbl_hud_gesture = self.lbl_badge_status
        self.lbl_iv_folder_name = self.lbl_badge_folder
        self.lbl_iv_file_name = self.lbl_badge_image
        self.lbl_iv_position = self.lbl_badge_image
        self.lbl_iv_zoom = self.lbl_badge_zoom
        self.hud_top_frame = self.badge_top_left
        self.hud_bottom_frame = self.badge_bottom_left

        # -------------------------------------------------------------
        # RIGHT: Live Camera & Gesture Controls Column (~26% width)
        # -------------------------------------------------------------
        self.iv_right_frame = tk.Frame(self.iv_center_frame, bg=THEME["bg_dark"], width=365)
        self.iv_right_frame.pack(side="right", fill="y", padx=(0, 0), pady=(0, 6))
        self.iv_right_frame.pack_propagate(False)

        # 1. LIVE CAMERA Card (Glowing Blue Border)
        self.card_iv_cam = tk.Frame(
            self.iv_right_frame,
            bg="#0A0D1A",
            highlightthickness=2,
            highlightbackground="#2563EB",
            bd=0,
        )
        self.card_iv_cam.pack(fill="x", pady=(0, 6))

        cam_hdr = tk.Frame(self.card_iv_cam, bg="#0A0D1A")
        cam_hdr.pack(fill="x", padx=12, pady=(6, 4))

        tk.Label(
            cam_hdr,
            text="●",
            font=("Segoe UI", 12, "bold"),
            fg="#22C55E",
            bg="#0A0D1A",
        ).pack(side="left", padx=(0, 6))

        tk.Label(
            cam_hdr,
            text="LIVE CAMERA",
            font=("Segoe UI", 10, "bold"),
            fg="#22C55E",
            bg="#0A0D1A",
        ).pack(side="left")

        cam_feed_box = tk.Frame(self.card_iv_cam, bg="#060914", height=155)
        cam_feed_box.pack_propagate(False)
        cam_feed_box.pack(fill="x", padx=8, pady=(0, 6))

        self.iv_webcam_canvas = tk.Label(
            cam_feed_box,
            text="[ Live Camera Feed ]",
            font=("Segoe UI", 9),
            fg=THEME["text_secondary"],
            bg="#060914",
        )
        self.iv_webcam_canvas.pack(fill="both", expand=True)

        # 2. GESTURE CONTROLS Card (Glowing Purple Border)
        self.card_iv_controls = tk.Frame(
            self.iv_right_frame,
            bg="#0E1026",
            highlightthickness=2,
            highlightbackground="#4F46E5",
            bd=0,
        )
        self.card_iv_controls.pack(fill="both", expand=True, pady=(0, 0))

        tk.Label(
            self.card_iv_controls,
            text="Gesture Controls",
            font=("Segoe UI", 11, "bold"),
            fg="#FFFFFF",
            bg="#0E1026",
        ).pack(anchor="w", padx=14, pady=(8, 6))

        guide_inner = tk.Frame(self.card_iv_controls, bg="#0E1026")
        guide_inner.pack(fill="both", expand=True, padx=14, pady=(0, 8))

        # 8 Exact Gesture Controls matching reference image
        gestures_data = [
            ("🖐", "1–10 Fingers", "#FBBF24", "Open Folder"),
            ("◀", "Swipe Left", "#38BDF8", "Previous Image"),
            ("▶", "Swipe Right", "#38BDF8", "Next Image"),
            ("👐", "Two Hands Apart", "#F472B6", "Zoom In"),
            ("👐", "Two Hands Together", "#FBBF24", "Zoom Out"),
            ("👌", "Pinch & Move", "#38BDF8", "Pan Image"),
            ("✋", "Open Palm", "#FB923C", "Reset View"),
            ("👍", "Thumbs Up", "#FBBF24", "Random Image"),
        ]
        for icon_str, trigger_str, color_hex, action_str in gestures_data:
            row = tk.Frame(guide_inner, bg="#0E1026")
            row.pack(fill="x", pady=2)
            tk.Label(row, text=icon_str, font=("Segoe UI Emoji", 10), fg=color_hex, bg="#0E1026").pack(side="left", padx=(0, 6))
            tk.Label(row, text=trigger_str, font=("Segoe UI", 9, "bold"), fg=color_hex, bg="#0E1026").pack(side="left")
            tk.Label(row, text=" : ", font=("Segoe UI", 9), fg="#94A3B8", bg="#0E1026").pack(side="left")
            tk.Label(row, text=action_str, font=("Segoe UI", 9), fg="#FFFFFF", bg="#0E1026").pack(side="left")

        # -------------------------------------------------------------
        # BOTTOM TOOLBAR: 6 Styled Pill Buttons matching reference image
        # -------------------------------------------------------------
        self.iv_bottom_toolbar = tk.Frame(self.image_viewer_frame, bg=THEME["bg_dark"], height=52)
        self.iv_bottom_toolbar.pack(fill="x", side="bottom", pady=(4, 6))

        bar_left = tk.Frame(self.iv_bottom_toolbar, bg=THEME["bg_dark"])
        bar_left.pack(side="left")

        # 1. Back to Folders Button (Purple)
        self.btn_back_folders = tk.Button(
            bar_left,
            text="←  Back to Folders",
            font=("Segoe UI", 10, "bold"),
            bg="#4F46E5",
            fg="#FFFFFF",
            activebackground="#6366F1",
            activeforeground="#FFFFFF",
            bd=0,
            relief="flat",
            cursor="hand2",
            padx=18,
            pady=7,
            command=self.exit_image_viewer,
        )
        self.btn_back_folders.pack(side="left")

        # Divider
        tk.Frame(bar_left, bg="#24304D", width=2, height=28).pack(side="left", padx=14)

        # 2. Zoom In (Blue)
        self.btn_zoom_in = tk.Button(
            bar_left,
            text="🔍  Zoom In",
            font=("Segoe UI", 10, "bold"),
            bg="#1D4ED8",
            fg="#FFFFFF",
            activebackground="#2563EB",
            activeforeground="#FFFFFF",
            bd=0,
            relief="flat",
            cursor="hand2",
            padx=16,
            pady=7,
            command=self._zoom_in,
        )
        self.btn_zoom_in.pack(side="left", padx=(0, 8))

        # 3. Zoom Out (Blue)
        self.btn_zoom_out = tk.Button(
            bar_left,
            text="🔍  Zoom Out",
            font=("Segoe UI", 10, "bold"),
            bg="#1D4ED8",
            fg="#FFFFFF",
            activebackground="#2563EB",
            activeforeground="#FFFFFF",
            bd=0,
            relief="flat",
            cursor="hand2",
            padx=16,
            pady=7,
            command=self._zoom_out,
        )
        self.btn_zoom_out.pack(side="left", padx=(0, 8))

        # 4. Reset (Cyan/Teal)
        self.btn_reset = tk.Button(
            bar_left,
            text="↺  Reset",
            font=("Segoe UI", 10, "bold"),
            bg="#0891B2",
            fg="#FFFFFF",
            activebackground="#0E7490",
            activeforeground="#FFFFFF",
            bd=0,
            relief="flat",
            cursor="hand2",
            padx=16,
            pady=7,
            command=self._reset_view,
        )
        self.btn_reset.pack(side="left")

        bar_right = tk.Frame(self.iv_bottom_toolbar, bg=THEME["bg_dark"])
        bar_right.pack(side="right")

        # 5. Previous Button (Purple)
        self.btn_prev = tk.Button(
            bar_right,
            text="◀  Previous",
            font=("Segoe UI", 10, "bold"),
            bg="#6D28D9",
            fg="#FFFFFF",
            activebackground="#7C3AED",
            activeforeground="#FFFFFF",
            bd=0,
            relief="flat",
            cursor="hand2",
            padx=22,
            pady=7,
            command=self._prev_image,
        )
        self.btn_prev.pack(side="left", padx=(0, 10))

        # 6. Next Button (Purple)
        self.btn_next = tk.Button(
            bar_right,
            text="Next  ▶",
            font=("Segoe UI", 10, "bold"),
            bg="#6D28D9",
            fg="#FFFFFF",
            activebackground="#7C3AED",
            activeforeground="#FFFFFF",
            bd=0,
            relief="flat",
            cursor="hand2",
            padx=22,
            pady=7,
            command=self._next_image,
        )
        self.btn_next.pack(side="left")

        # Bottom Control Toolbar
        self.bottom_bar = tk.Frame(self.root, bg=THEME["bg_card"], height=56)
        self.bottom_bar.pack(fill="x", side="bottom", padx=12, pady=(0, 10))

        btn_box = tk.Frame(self.bottom_bar, bg=THEME["bg_card"])
        btn_box.pack(side="left", padx=12, pady=8)

        self.btn_start = tk.Button(
            btn_box,
            text="Start Detection",
            font=("Segoe UI", 10, "bold"),
            bg=THEME["accent_green"],
            fg="#000000",
            activebackground="#00C853",
            padx=18,
            pady=6,
            relief="flat",
            cursor="hand2",
            command=self.start_detection,
        )
        self.btn_start.pack(side="left", padx=(0, 8))

        self.btn_stop = tk.Button(
            btn_box,
            text="Stop Detection",
            font=("Segoe UI", 10),
            bg=THEME["bg_card_secondary"],
            fg=THEME["text_secondary"],
            activebackground=THEME["border"],
            state="disabled",
            padx=18,
            pady=6,
            relief="flat",
            cursor="hand2",
            command=self.stop_detection,
        )
        self.btn_stop.pack(side="left", padx=(0, 8))

        self.btn_settings = tk.Button(
            btn_box,
            text="Settings",
            font=("Segoe UI", 10),
            bg=THEME["bg_card_secondary"],
            fg=THEME["text_primary"],
            activebackground=THEME["border"],
            padx=14,
            pady=6,
            relief="flat",
            cursor="hand2",
            command=self.open_settings,
        )
        self.btn_settings.pack(side="left", padx=(0, 8))

        self.btn_fullscreen = tk.Button(
            btn_box,
            text="⛶ Fullscreen (F11)",
            font=("Segoe UI", 10),
            bg=THEME["bg_card_secondary"],
            fg=THEME["accent_cyan"],
            activebackground=THEME["border"],
            padx=14,
            pady=6,
            relief="flat",
            cursor="hand2",
            command=self.toggle_fullscreen,
        )
        self.btn_fullscreen.pack(side="left", padx=(0, 8))

        btn_exit = tk.Button(
            self.bottom_bar,
            text="Exit",
            font=("Segoe UI", 10),
            bg=THEME["bg_card_secondary"],
            fg=THEME["text_primary"],
            activebackground=THEME["border"],
            padx=14,
            pady=6,
            relief="flat",
            cursor="hand2",
            command=self.on_exit,
        )
        btn_exit.pack(side="right", padx=12, pady=8)

    def _on_escape_pressed(self, event=None):
        """Handle Escape key globally: exits Image Viewer Mode if active."""
        if self.mode_manager.current_mode == AppMode.IMAGE_VIEWER:
            self.exit_image_viewer()

    def _prev_image(self):
        """Navigate to previous image."""
        if self.image_engine.prev_image():
            self._render_active_image()
            self._update_image_hud("Previous Image")

    def _next_image(self):
        """Navigate to next image."""
        if self.image_engine.next_image():
            self._render_active_image()
            self._update_image_hud("Next Image")

    def _random_image(self):
        """Navigate to random image."""
        if self.image_engine.next_random_image():
            self._render_active_image()
            self._update_image_hud("Random Image")

    def _zoom_in(self):
        """Zoom in image by 15%."""
        self.image_engine.apply_zoom(0.15)
        self._render_active_image()
        self._update_image_hud("Zoom In (+15%)")

    def _zoom_out(self):
        """Zoom out image by 15%."""
        self.image_engine.apply_zoom(-0.15)
        self._render_active_image()
        self._update_image_hud("Zoom Out (-15%)")

    def _reset_view(self):
        """Reset image zoom to 1.0 and pan to center."""
        self.image_engine.reset_transform()
        self._render_active_image()
        self._update_image_hud("View Reset")

    def _update_image_hud(self, gesture_name: str = "", gesture_status: str = ""):
        """Update Image Viewer floating badges and status with current photograph details."""
        fname, idx, total, zoom = self.image_engine.get_info()

        # Clean folder display name (e.g. '03_Birds' -> 'Birds')
        clean_name = self.active_folder_name if self.active_folder_name else "None"
        if "_" in clean_name and clean_name[:2].isdigit():
            clean_name = clean_name[3:]

        folder_str = f"Folder: {self.active_folder_index}  |  Name: {clean_name}"
        img_str = f"Image: {idx} / {total}" if total > 0 else "Image: 0 / 0"
        zoom_str = f"🔍 Zoom: {int(zoom * 100)}%"

        if hasattr(self, "lbl_badge_folder"):
            self.lbl_badge_folder.config(text=folder_str)
        if hasattr(self, "lbl_badge_image"):
            self.lbl_badge_image.config(text=img_str)
        if hasattr(self, "lbl_badge_zoom"):
            self.lbl_badge_zoom.config(text=zoom_str)

        if hasattr(self, "lbl_badge_status"):
            if gesture_name:
                self.lbl_badge_status.config(text=gesture_name)
            else:
                self.lbl_badge_status.config(text="Swipe Left/Right : Previous/Next Image")

        if hasattr(self, "lbl_iv_header_info") and self.lbl_iv_header_info is not None:
            self.lbl_iv_header_info.config(text=f"{folder_str}   |   {img_str}   |   {zoom_str}")

    def _update_progress_bar(self, ratio: float):
        """Draw progress bar fill onto the canvas."""
        self.progress_canvas.delete("bar")
        w = self.progress_canvas.winfo_width()
        h = self.progress_canvas.winfo_height()
        if w <= 1:
            w = 360
        if h <= 1:
            h = 16

        fill_w = max(0, min(w, int(w * ratio)))
        if fill_w > 0:
            fill_color = THEME["accent_green"] if ratio >= 1.0 else THEME["accent_cyan"]
            self.progress_canvas.create_rectangle(
                0, 0, fill_w, h, fill=fill_color, width=0, tags="bar"
            )

    def _update_folder_list_view(self):
        """Refresh folder manager and update listbox preview."""
        root_dir = self.folder_manager.get_root_directory()
        if not root_dir:
            self.lbl_root_path.config(text="Root: (No folder selected)")
            self.folder_listbox.delete(0, tk.END)
            self.folder_listbox.insert(tk.END, "  [No root folder selected]")
            return

        self.lbl_root_path.config(text=f"Root: {root_dir}")
        folders = self.folder_manager.refresh_folders()
        self.folder_listbox.delete(0, tk.END)

        if not folders:
            self.folder_listbox.insert(tk.END, "  [0 folders found in root]")
        else:
            for idx, name in enumerate(folders, start=1):
                prefix = f"{idx:2d}." if idx <= 10 else f"[{idx}]."
                self.folder_listbox.insert(tk.END, f" {prefix} {name}")

    def select_root_folder(self):
        """Prompt user to select a root directory."""
        initial = self.folder_manager.get_root_directory() or os.path.expanduser("~")
        chosen = filedialog.askdirectory(
            title="Select GestureFolder Root Directory",
            initialdir=initial,
            parent=self.root,
        )
        if chosen:
            success, msg = self.folder_manager.set_root_directory(chosen)
            if success:
                self.config["root_folder"] = chosen
                save_config(self.config)
                self._update_folder_list_view()
                self.lbl_status.config(text=msg, fg=THEME["accent_green"])
            else:
                messagebox.showerror("Folder Error", msg, parent=self.root)

    def load_sample_folders(self):
        """Quickly load the built-in SampleFolders demo directory."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(script_dir, "SampleFolders"),
            os.path.abspath("SampleFolders"),
            get_resource_path("SampleFolders"),
        ]
        sample_path = ""
        for cand in candidates:
            if os.path.exists(cand) and os.path.isdir(cand):
                sample_path = os.path.abspath(cand)
                break

        if sample_path:
            success, msg = self.folder_manager.set_root_directory(sample_path)
            if success:
                self.config["root_folder"] = sample_path
                save_config(self.config)
                self._update_folder_list_view()
                self.lbl_status.config(text=f"Loaded SampleFolders ({self.folder_manager.get_folder_count()} folders).", fg=THEME["accent_green"])
            else:
                messagebox.showerror("Folder Error", msg, parent=self.root)
        else:
            messagebox.showwarning("Notice", "SampleFolders directory not found.", parent=self.root)

    def open_settings(self):
        """Open settings modal."""
        SettingsModal(self.root, self.config, self._apply_settings)

    def _apply_settings(self, new_cfg: Dict[str, Any]):
        """Apply updated configuration parameters."""
        self.config = new_cfg
        self.stability_manager.hold_seconds = float(new_cfg.get("hold_seconds", 0.5))
        self.stability_manager.hold_frames = int(new_cfg.get("hold_frames", 5))
        self.stability_manager.confidence_threshold = float(new_cfg.get("confidence_threshold", 0.65))
        self.image_controller.swipe_min_distance = float(new_cfg.get("swipe_min_distance", 0.06))
        self.image_controller.swipe_cooldown = float(new_cfg.get("swipe_cooldown", 0.35))
        self.image_controller.zoom_sensitivity = float(new_cfg.get("zoom_sensitivity", 2.8))
        self.image_controller.pan_sensitivity = float(new_cfg.get("pan_sensitivity", 950.0))
        self.image_controller.discrete_cooldown = float(new_cfg.get("gesture_cooldown", 0.4))

        model_path = new_cfg.get("model_path", "gesture_model.pkl")
        if model_path != self.classifier.model_path:
            success, msg = self.classifier.load_model(model_path)
            if not success:
                self.lbl_status.config(text=msg, fg=THEME["accent_red"])

        self.lbl_status.config(text="Settings saved successfully.", fg=THEME["accent_green"])

    def toggle_fullscreen(self, event=None):
        """Toggle between full-screen and standard windowed mode."""
        if self.is_fullscreen:
            self.exit_fullscreen()
        else:
            self.enter_fullscreen()

    def enter_fullscreen(self):
        """Expand application into borderless full-screen view."""
        self.is_fullscreen = True
        self.root.attributes("-fullscreen", True)
        self.header.pack_forget()
        self.bottom_bar.pack_forget()
        self.view_container.pack_configure(padx=0, pady=0)
        self.root.after(50, self._render_active_image)

    def exit_fullscreen(self):
        """Restore windowed desktop mode."""
        self.is_fullscreen = False
        self.root.attributes("-fullscreen", False)
        self.header.pack(fill="x", side="top", padx=12, pady=(10, 6), before=self.view_container)
        if self.mode_manager.current_mode == AppMode.FOLDER_SELECTION:
            if hasattr(self, "bottom_bar"):
                self.bottom_bar.pack(fill="x", side="bottom", padx=12, pady=(0, 10))
            if hasattr(self, "header_badge_box"):
                self.header_badge_box.pack(side="right", padx=12, pady=8)
        self.view_container.pack_configure(padx=12, pady=4)
        self.root.after(50, self._render_active_image)

    def _on_escape_pressed(self, event=None):
        """Escape exits full-screen mode or returns to folder selection."""
        if self.is_fullscreen:
            self.exit_fullscreen()
        elif self.mode_manager.current_mode == AppMode.IMAGE_VIEWER:
            self.exit_image_viewer()

    def _on_user_activity(self, event=None):
        """Reveal floating HUD overlays on mouse movement and reset auto-hide timer."""
        if self.mode_manager.current_mode == AppMode.IMAGE_VIEWER:
            self._show_hud_overlays()

    def _on_canvas_configure(self, event=None):
        """Handle canvas resize to smoothly re-render active image."""
        if self.mode_manager.current_mode == AppMode.IMAGE_VIEWER and self.image_engine.has_image():
            self._render_active_image()

    def _show_hud_overlays(self, gesture_msg: str = ""):
        """Legacy helper maintained for backward compatibility."""
        if gesture_msg and hasattr(self, "lbl_iv_gesture"):
            self.lbl_iv_gesture.config(text=gesture_msg)

    def _hide_hud_overlays(self):
        """Legacy helper maintained for backward compatibility."""
        pass

    def enter_image_viewer(self, folder_path: str, folder_name: str, folder_index: int = 0):
        """
        Transition into IMAGE_VIEWER mode with strict neutral gating.
        Loads folder photographs into ImageTransformEngine, keeps live camera visible
        in the right panel, and displays photograph directly in the left panel.
        """
        is_birds = "03_Birds" in folder_path or "Birds" in folder_name
        has_images = self.image_engine.load_folder(folder_path, start_with_random=not is_birds)
        self.active_folder_path = folder_path
        self.active_folder_name = folder_name
        self.active_folder_index = folder_index

        self.mode_manager.set_mode(AppMode.IMAGE_VIEWER, require_neutral=True)
        self.image_controller.reset_tracking()

        # Update UI view: hide folder selection, hide bottom bar & header badges, show image viewer
        self.folder_selection_frame.pack_forget()
        if hasattr(self, "bottom_bar"):
            self.bottom_bar.pack_forget()
        if hasattr(self, "header_badge_box"):
            self.header_badge_box.pack_forget()
        self.image_viewer_frame.pack(fill="both", expand=True)

        self.lbl_mode_badge.config(
            text="  MODE: IMAGE VIEWER  ",
            fg=THEME["accent_cyan"],
            bg="#0D2E3B",
        )

        # Enter fullscreen if configured
        if self.config.get("fullscreen_on_open", False):
            self.enter_fullscreen()

        self._update_image_hud("Ready", "Active in Image Viewer Mode")
        self._render_active_image()

        if not has_images:
            messagebox.showinfo(
                "No Images in Folder",
                f"Folder '{folder_name}' contains no supported photographs (.jpg, .png, .webp).",
                parent=self.root,
            )

    def exit_image_viewer(self):
        """
        Exit IMAGE_VIEWER mode and transition back to FOLDER_SELECTION
        with strict neutral release requirement.
        """
        if self.mode_manager.current_mode != AppMode.IMAGE_VIEWER:
            return

        if self.is_fullscreen:
            self.exit_fullscreen()

        self.mode_manager.set_mode(AppMode.FOLDER_SELECTION, require_neutral=True)
        self.stability_manager.unlock_and_require_neutral()
        self.image_controller.reset_tracking()

        self.image_viewer_frame.pack_forget()
        if hasattr(self, "bottom_bar"):
            self.bottom_bar.pack(fill="x", side="bottom", padx=12, pady=(0, 10))
        if hasattr(self, "header_badge_box"):
            self.header_badge_box.pack(side="right", padx=12, pady=8)
        self.folder_selection_frame.pack(fill="both", expand=True)

        self.lbl_mode_badge.config(
            text="  MODE: FOLDER SELECTION  ",
            fg=THEME["accent_gold"],
            bg=THEME["bg_card_secondary"],
        )
        self.lbl_status.config(
            text="Returned to Folder Selection. Show neutral fist (0) or clear hands to select next folder.",
            fg=THEME["accent_cyan"],
        )

    def start_detection(self):
        """Start the background webcam capture thread."""
        if self.is_detecting:
            return

        if not self.classifier.is_loaded:
            success, msg = self.classifier.load_model(self.config.get("model_path", "gesture_model.pkl"))
            if not success:
                messagebox.showerror(
                    "Model Error",
                    f"Gesture classifier is not ready:\n{msg}\n\nPlease run 'python train_model.py' to generate the model.",
                    parent=self.root,
                )
                return

        try:
            if self.hand_detector is None:
                self.hand_detector = HandDetector(
                    static_image_mode=False,
                    max_num_hands=self.config.get("max_hands", 2),
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
        except Exception as e:
            messagebox.showerror("MediaPipe Error", f"Failed to initialize hand detector:\n{e}", parent=self.root)
            return

        self.is_detecting = True
        self.stop_event.clear()
        self.stability_manager.reset_all()
        self.image_controller.reset_tracking()

        self.btn_start.config(state="disabled", bg=THEME["bg_card_secondary"], fg=THEME["text_secondary"])
        self.btn_stop.config(state="normal", bg=THEME["accent_red"], fg="#FFFFFF")
        self.lbl_cam_badge.config(text="  CAMERA: ACTIVE  ", fg=THEME["accent_green"], bg="#0E2919")
        if hasattr(self, "lbl_fs_cam_status"):
            self.lbl_fs_cam_status.config(text="● ACTIVE", fg=THEME["accent_green"])
        if hasattr(self, "lbl_iv_cam_status"):
            self.lbl_iv_cam_status.config(text="● ACTIVE", fg=THEME["accent_green"])
        self.lbl_status.config(text="Camera active. Tracking hands...", fg=THEME["accent_cyan"])

        cam_idx = self.config.get("camera_index", 0)
        self.capture_thread = threading.Thread(
            target=self._capture_worker,
            args=(cam_idx,),
            daemon=True,
        )
        self.capture_thread.start()

        self.root.after(10, self._process_frame_queue)

    def stop_detection(self):
        """Stop detection and release camera."""
        if not self.is_detecting:
            return

        self.is_detecting = False
        self.stop_event.set()

        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.0)

        if self.hand_detector:
            self.hand_detector.close()
            self.hand_detector = None

        self.stability_manager.reset_all()
        self.image_controller.reset_tracking()

        self.btn_start.config(state="normal", bg=THEME["accent_green"], fg="#000000")
        self.btn_stop.config(state="disabled", bg=THEME["bg_card_secondary"], fg=THEME["text_secondary"])
        self.lbl_cam_badge.config(text="  CAMERA: STOPPED  ", fg=THEME["text_secondary"], bg=THEME["bg_card_secondary"])
        if hasattr(self, "lbl_fs_cam_status"):
            self.lbl_fs_cam_status.config(text="● STOPPED", fg=THEME["text_secondary"])
        if hasattr(self, "lbl_iv_cam_status"):
            self.lbl_iv_cam_status.config(text="● STOPPED", fg=THEME["text_secondary"])
        self.video_canvas.config(image="", text="[ Camera Stopped ]\nClick 'Start Detection' to resume")
        if hasattr(self, "iv_webcam_canvas"):
            self.iv_webcam_canvas.config(image="", text="[ Camera Stopped ]")
        self.lbl_finger_count.config(text="--", fg=THEME["accent_gold"])
        self.lbl_confidence.config(text="Confidence: --")
        self.lbl_hands_detected.config(text="Hands: None")
        self.lbl_stability_status.config(text="Status: Stopped")
        self._update_progress_bar(0.0)

    def _capture_worker(self, camera_index: int):
        """
        Background worker thread: reads frames from OpenCV webcam,
        tracks hands, and routes landmark observations strictly by active mode.
        """
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            self.root.after(0, lambda: self._on_camera_error("Failed to open webcam. Check camera connection/permissions."))
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        try:
            while not self.stop_event.is_set():
                if not self.mode_manager.is_camera_active() or self.is_dialog_open:
                    time.sleep(0.04)
                    continue

                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.02)
                    continue

                frame = cv2.flip(frame, 1)

                # Process MediaPipe tracking
                _, results = self.hand_detector.find_hands(frame, draw=False)
                hand_lms = results.multi_hand_landmarks if results else []
                hand_count = len(hand_lms) if hand_lms else 0

                # Create annotated frame with live camera feed and hand landmarks overlay
                annotated_frame = frame.copy()
                if hand_count > 0 and hand_lms:
                    h_img, w_img, _ = annotated_frame.shape
                    for single_hand in hand_lms:
                        for s_idx, e_idx in HAND_CONNECTIONS:
                            if s_idx < len(single_hand) and e_idx < len(single_hand):
                                p1, p2 = single_hand[s_idx], single_hand[e_idx]
                                cv2.line(
                                    annotated_frame,
                                    (int(p1.x * w_img), int(p1.y * h_img)),
                                    (int(p2.x * w_img), int(p2.y * h_img)),
                                    (0, 215, 255),
                                    2,
                                )
                        for pt in single_hand:
                            px, py = int(pt.x * w_img), int(pt.y * h_img)
                            cv2.circle(annotated_frame, (px, py), 5, (0, 230, 118), -1)
                            cv2.circle(annotated_frame, (px, py), 6, (255, 255, 255), 1)

                active_mode = self.mode_manager.current_mode

                # -------------------------------------------------------------
                # ROUTE 1: FOLDER SELECTION MODE (SYSTEM A)
                # -------------------------------------------------------------
                if active_mode == AppMode.FOLDER_SELECTION:
                    if self.mode_manager.requires_neutral_release:
                        is_neutral = False
                        if hand_count > 0:
                            is_neutral = ImageGestureController.is_fist_neutral(hand_lms[0])
                        self.mode_manager.check_and_update_neutral(is_neutral, hand_count > 0)

                    predicted_class = None
                    confidence = 0.0

                    if self.mode_manager.can_execute_folder_command():
                        features = None
                        if hand_lms and hand_count > 0:
                            features, _ = FeatureExtractor.extract_features(hand_lms, results.multi_handedness)

                        if features is not None and hand_count > 0:
                            predicted_class, confidence = self.classifier.predict(features)

                        stability_info = self.stability_manager.update(
                            predicted_class=predicted_class,
                            confidence=confidence,
                            hands_detected=(hand_count > 0),
                        )
                    else:
                        stability_info = {
                            "candidate_class": None,
                            "confidence": 0.0,
                            "progress": 0.0,
                            "is_locked": False,
                            "locked_class": None,
                            "is_neutral": False,
                            "status": "Awaiting neutral release...",
                            "awaiting_neutral": True,
                        }

                    try:
                        if self.frame_queue.full():
                            self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait({
                            "mode": AppMode.FOLDER_SELECTION,
                            "frame": annotated_frame,
                            "hand_lms": hand_lms,
                            "hand_count": hand_count,
                            "predicted_class": predicted_class,
                            "confidence": confidence,
                            "stability": stability_info,
                        })
                    except queue.Full:
                        pass

                # -------------------------------------------------------------
                # ROUTE 2: IMAGE VIEWER MODE (SYSTEM B)
                # -------------------------------------------------------------
                elif active_mode == AppMode.IMAGE_VIEWER:
                    if self.mode_manager.requires_neutral_release:
                        is_neutral = False
                        if hand_count > 0:
                            is_neutral = ImageGestureController.is_fist_neutral(hand_lms[0])
                        self.mode_manager.check_and_update_neutral(is_neutral, hand_count > 0)

                    image_cmd = None
                    if self.mode_manager.can_execute_image_command():
                        image_cmd = self.image_controller.process_hands(hand_lms)
                    else:
                        image_cmd = {
                            "action": "NONE",
                            "zoom_delta": 0.0,
                            "pan_delta_x": 0.0,
                            "pan_delta_y": 0.0,
                            "status": "Awaiting neutral release...",
                            "gesture_name": "Awaiting Neutral",
                        }

                    try:
                        if self.frame_queue.full():
                            self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait({
                            "mode": AppMode.IMAGE_VIEWER,
                            "frame": annotated_frame,
                            "hand_count": hand_count,
                            "image_cmd": image_cmd,
                        })
                    except queue.Full:
                        pass

        finally:
            cap.release()

    def _on_camera_error(self, err_msg: str):
        """Handle webcam failure gracefully."""
        self.stop_detection()
        messagebox.showerror("Camera Error", err_msg, parent=self.root)
        self.lbl_status.config(text=err_msg, fg=THEME["accent_red"])

    def _process_frame_queue(self):
        """Process incoming frames and dispatch commands on main thread."""
        if not self.is_detecting:
            return

        try:
            # Drain queue to guarantee zero latency and always display newest frame
            latest_data = None
            while True:
                try:
                    latest_data = self.frame_queue.get_nowait()
                except queue.Empty:
                    break

            if latest_data is None:
                if self.is_detecting:
                    self.root.after(10, self._process_frame_queue)
                return

            data = latest_data
            mode = data["mode"]
            frame = data.get("frame")

            # ---------------------------------------------------------
            # DISPATCH: FOLDER SELECTION MODE
            # ---------------------------------------------------------
            if mode == AppMode.FOLDER_SELECTION:
                hand_count = data.get("hand_count", 0)
                predicted_class = data.get("predicted_class")
                confidence = data.get("confidence", 0.0)
                stab = data.get("stability", {})

                # Render live camera video onto self.video_canvas
                if frame is not None:
                    cw = max(320, self.video_canvas.winfo_width())
                    ch = max(240, self.video_canvas.winfo_height())
                    h, w, _ = frame.shape
                    scale = min(cw / w, ch / h)
                    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
                    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    display_buf = np.zeros((ch, cw, 3), dtype=np.uint8)
                    display_buf[:] = (17, 19, 23)
                    ox = (cw - nw) // 2
                    oy = (ch - nh) // 2
                    display_buf[oy:oy+nh, ox:ox+nw] = resized

                    rgb_buf = cv2.cvtColor(display_buf, cv2.COLOR_BGR2RGB)
                    pil_buf = Image.fromarray(rgb_buf)
                    tk_buf = ImageTk.PhotoImage(image=pil_buf)
                    self.video_canvas.img_tk = tk_buf
                    self.video_canvas.config(image=tk_buf, text="")

                if hand_count == 0 or predicted_class is None:
                    self.lbl_finger_count.config(text="--", fg=THEME["text_secondary"])
                    self.lbl_confidence.config(text="Confidence: --")
                    self.lbl_hands_detected.config(text="Hands: None", fg=THEME["text_secondary"])
                    self.lbl_matched_folder.config(text="Target: None")
                elif predicted_class == 0:
                    self.lbl_finger_count.config(text="0", fg=THEME["accent_cyan"])
                    self.lbl_confidence.config(text=f"Confidence: {int(confidence * 100)}%")
                    self.lbl_hands_detected.config(text=f"Hands: {hand_count} (Fist)", fg=THEME["accent_cyan"])
                    self.lbl_matched_folder.config(text="Target: Neutral State (No Action)")
                else:
                    self.lbl_finger_count.config(text=str(predicted_class), fg=THEME["accent_gold"])
                    self.lbl_confidence.config(text=f"Confidence: {int(confidence * 100)}%")
                    self.lbl_hands_detected.config(text=f"Hands: {hand_count}", fg=THEME["accent_green"])

                    ok, f_path, f_name = self.folder_manager.get_folder_by_index(predicted_class)
                    if ok:
                        self.lbl_matched_folder.config(text=f"Target [{predicted_class}]: {f_name}")
                        self._highlight_folder_index(predicted_class)
                    else:
                        self.lbl_matched_folder.config(text=f"Target [{predicted_class}]: {f_name}")

                self.lbl_stability_status.config(text=f"Status: {stab.get('status', 'Idle')}")
                self._update_progress_bar(stab.get("progress", 0.0))

                if stab.get("is_locked") and not self.is_dialog_open:
                    locked_num = stab.get("locked_class")
                    if locked_num and locked_num > 0:
                        self._handle_locked_folder_gesture(locked_num)

            # ---------------------------------------------------------
            # DISPATCH: IMAGE VIEWER MODE
            # ---------------------------------------------------------
            elif mode == AppMode.IMAGE_VIEWER:
                # 1. Render continuous LIVE webcam video onto self.iv_webcam_canvas
                if frame is not None and hasattr(self, "iv_webcam_canvas"):
                    cw = max(240, self.iv_webcam_canvas.winfo_width())
                    ch = max(180, self.iv_webcam_canvas.winfo_height())
                    h, w, _ = frame.shape
                    scale = min(cw / w, ch / h)
                    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
                    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    display_buf = np.zeros((ch, cw, 3), dtype=np.uint8)
                    display_buf[:] = (17, 19, 23)
                    ox = (cw - nw) // 2
                    oy = (ch - nh) // 2
                    display_buf[oy:oy+nh, ox:ox+nw] = resized

                    rgb_buf = cv2.cvtColor(display_buf, cv2.COLOR_BGR2RGB)
                    pil_buf = Image.fromarray(rgb_buf)
                    tk_buf = ImageTk.PhotoImage(image=pil_buf)
                    self.iv_webcam_canvas.img_tk = tk_buf
                    self.iv_webcam_canvas.config(image=tk_buf, text="")

                # 2. Process image commands from System B
                cmd = data.get("image_cmd")
                if cmd:
                    action = cmd.get("action", "NONE")
                    gname = cmd.get("gesture_name", "Ready")
                    gstatus = cmd.get("status", "")
                    needs_render = False

                    if action == "PREV_IMAGE":
                        self.image_engine.prev_image()
                        needs_render = True
                    elif action == "NEXT_IMAGE":
                        self.image_engine.next_image()
                        needs_render = True
                    elif action == "RANDOM_IMAGE":
                        self.image_engine.next_random_image()
                        needs_render = True
                    elif action in ("ZOOM_IN", "ZOOM_OUT"):
                        self.image_engine.apply_zoom(cmd.get("zoom_delta", 0.0))
                        needs_render = True
                    elif action == "PAN":
                        self.image_engine.apply_pan(cmd.get("pan_delta_x", 0.0), cmd.get("pan_delta_y", 0.0))
                        needs_render = True
                    elif action == "RESET":
                        self.image_engine.reset_transform()
                        needs_render = True

                    if needs_render:
                        self._render_active_image()

                    gesture_display_map = {
                        "PREV_IMAGE": "Swipe Left : Previous Image",
                        "NEXT_IMAGE": "Swipe Right : Next Image",
                        "RANDOM_IMAGE": "Thumbs Up : Random Image",
                        "ZOOM_IN": "Two Hands Apart : Zoom In",
                        "ZOOM_OUT": "Two Hands Together : Zoom Out",
                        "PAN": "Pinch & Move : Pan Image",
                        "RESET": "Open Palm : Reset View",
                    }
                    display_text = gesture_display_map.get(
                        action,
                        gname if gname not in ("None", "Ready", "") else "Swipe Left/Right : Previous/Next Image"
                    )
                    self._update_image_hud(gesture_name=display_text, gesture_status=gstatus)

        except queue.Empty:
            pass
        except Exception as e:
            print(f"[Queue] Error in frame dispatcher: {e}")

        if self.is_detecting:
            self.root.after(10, self._process_frame_queue)

    def _render_active_image(self):
        """Render transformed image on the large canvas with aspect-ratio preservation."""
        cw = max(200, self.photo_card.winfo_width()) if hasattr(self, "photo_card") else max(200, self.image_canvas.winfo_width())
        ch = max(200, self.photo_card.winfo_height()) if hasattr(self, "photo_card") else max(200, self.image_canvas.winfo_height())
        if cw <= 200 or ch <= 200:
            if self.is_fullscreen:
                cw = max(800, int(self.root.winfo_screenwidth() * 0.72))
                ch = max(600, self.root.winfo_screenheight() - 80)
            else:
                cw = max(600, int(self.root.winfo_width() * 0.70))
                ch = max(400, self.root.winfo_height() - 160)

        rendered = self.image_engine.render(cw, ch)

        if rendered is not None:
            tk_img = ImageTk.PhotoImage(image=rendered)
            self.image_canvas.img_tk = tk_img
            self.image_canvas.config(image=tk_img, text="")
        else:
            self.image_canvas.config(
                image="",
                text="[ No Photograph Loaded ]\nPress Esc or Backspace to return to folder selection.",
                fg=THEME["text_secondary"],
            )

        # Ensure corner badges stay on top of the image canvas
        if hasattr(self, "badge_top_left"):
            self.badge_top_left.lift()
        if hasattr(self, "badge_top_right"):
            self.badge_top_right.lift()
        if hasattr(self, "badge_bottom_left"):
            self.badge_bottom_left.lift()

        self._update_image_hud()

    def _highlight_folder_index(self, folder_idx: int):
        """Highlight the corresponding folder in the preview listbox."""
        if 1 <= folder_idx <= self.folder_listbox.size():
            self.folder_listbox.selection_clear(0, tk.END)
            self.folder_listbox.selection_set(folder_idx - 1)
            self.folder_listbox.see(folder_idx - 1)

    def _handle_locked_folder_gesture(self, folder_idx: int):
        """
        Handle locked gesture (classes 1-10):
        Automatically loads folder photographs and opens Image Viewer DIRECTLY.
        Never opens File Explorer, external viewers, or file listings.
        """
        self.is_dialog_open = True

        ok, folder_path, folder_name = self.folder_manager.get_folder_by_index(folder_idx)
        if not ok:
            if not self.folder_manager.get_root_directory():
                self.load_sample_folders()
                ok, folder_path, folder_name = self.folder_manager.get_folder_by_index(folder_idx)

            if not ok:
                if not self.folder_manager.get_root_directory():
                    self.lbl_status.config(
                        text="No root directory selected. Please select a folder.",
                        fg=THEME["accent_gold"],
                    )
                    ans = messagebox.askyesno(
                        "GestureFolder – Root Directory Required",
                        f"Gesture {folder_idx} locked!\n\nNo root directory is selected yet.\nWould you like to select a folder directory now?",
                        parent=self.root,
                    )
                    if ans:
                        self.select_root_folder()
                else:
                    self.lbl_status.config(
                        text=f"Selection Error: {folder_name}",
                        fg=THEME["accent_red"],
                    )
                    messagebox.showinfo("GestureFolder – Notice", folder_name, parent=self.root)

                self.mode_manager.set_mode(AppMode.FOLDER_SELECTION, require_neutral=True)
                self.stability_manager.unlock_and_require_neutral()
                self.is_dialog_open = False
                return

        # Direct image display - NO Windows File Explorer!
        if self.config.get("auto_open", True):
            auto_delay = float(self.config.get("auto_open_delay", 0.08))
            self.lbl_status.config(
                text=f"Opening Photograph from [{folder_idx}]: {folder_name}...",
                fg=THEME["accent_green"],
            )

            def execute_direct_open():
                self.is_dialog_open = False
                # Open directly inside the application - NEVER open Windows File Explorer!
                self.enter_image_viewer(folder_path, folder_name, folder_index=folder_idx)

            if auto_delay > 0:
                self.root.after(int(auto_delay * 1000), execute_direct_open)
            else:
                execute_direct_open()
        else:
            # Manual confirmation mode
            self.mode_manager.set_mode(AppMode.CONFIRMATION, require_neutral=False)

            def on_confirm():
                self.is_dialog_open = False
                # Direct image display - NO File Explorer!
                self.enter_image_viewer(folder_path, folder_name, folder_index=folder_idx)

            def on_cancel():
                self.is_dialog_open = False
                self.lbl_status.config(text="Photograph opening cancelled by user.", fg=THEME["accent_gold"])
                self.mode_manager.set_mode(AppMode.FOLDER_SELECTION, require_neutral=True)
                self.stability_manager.unlock_and_require_neutral()

            ConfirmationModal(
                parent=self.root,
                detected_number=folder_idx,
                folder_name=folder_name,
                folder_path=folder_path,
                on_confirm=on_confirm,
                on_cancel=on_cancel,
            )

    def on_exit(self):
        """Clean shutdown and exit."""
        self.mode_manager.set_mode(AppMode.EXIT, require_neutral=False)
        self.stop_detection()
        self.root.destroy()


def main():
    """Application entry point."""
    root = tk.Tk()
    app = GestureFolderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
