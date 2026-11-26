"""
Dataset Collection Module for GestureFolder.

Interactive webcam application to capture and record hand landmark datasets (classes 0-10)
into a structured CSV file for machine learning training.
"""

import os
import sys
import time
import argparse
from typing import Dict, List, Optional
import cv2
import numpy as np

# Ensure utils directory is on path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from utils.hand_detector import HandDetector
from utils.feature_extractor import FeatureExtractor, get_feature_names, TOTAL_FEATURES


DEFAULT_DATASET_DIR = "dataset"
DEFAULT_DATASET_FILE = os.path.join(DEFAULT_DATASET_DIR, "gesture_data.csv")
CAPTURE_INTERVAL_SEC = 0.12  # Controlled capture rate (~8 fps) to avoid near-duplicate frames


class DatasetCollector:
    """
    Manages live webcam stream, MediaPipe landmark extraction,
    and recording of labeled feature vectors to CSV.
    """

    def __init__(
        self,
        output_csv: str = DEFAULT_DATASET_FILE,
        camera_index: int = 0,
    ):
        self.output_csv = os.path.abspath(output_csv)
        self.camera_index = camera_index
        self.session_id = f"session_{int(time.time())}"

        # Ensure output directory exists
        os.makedirs(os.path.dirname(self.output_csv), exist_ok=True)

        # State tracking
        self.selected_class: int = 1
        self.is_recording: bool = False
        self.last_capture_time: float = 0.0
        self.class_counts: Dict[int, int] = {i: 0 for i in range(11)}
        self.session_samples_count: int = 0

        # Load existing sample counts if dataset already exists
        self._load_existing_counts()

        # Initialize detector
        self.detector = HandDetector(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    def _load_existing_counts(self) -> None:
        """Read existing CSV file to resume counts and preserve data."""
        if not os.path.exists(self.output_csv):
            # Create file with headers
            headers = ["session_id", "label"] + get_feature_names()
            with open(self.output_csv, "w", encoding="utf-8") as f:
                f.write(",".join(headers) + "\n")
            print(f"[DatasetCollector] Initialized new dataset file: {self.output_csv}")
            return

        try:
            with open(self.output_csv, "r", encoding="utf-8") as f:
                lines = f.readlines()

            for line in lines[1:]:  # skip header
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) >= 2:
                    try:
                        lbl = int(parts[1])
                        if lbl in self.class_counts:
                            self.class_counts[lbl] += 1
                    except ValueError:
                        pass

            total_existing = sum(self.class_counts.values())
            print(f"[DatasetCollector] Loaded existing dataset with {total_existing} samples.")
        except Exception as e:
            print(f"[DatasetCollector] Warning loading existing dataset: {e}")

    def save_sample(self, features: np.ndarray, label: int) -> bool:
        """
        Append a single 126-feature landmark sample to CSV.

        Args:
            features: 126-D numpy array.
            label: Class label (0 to 10).

        Returns:
            True if sample was successfully appended.
        """
        if features is None or len(features) != TOTAL_FEATURES:
            return False

        try:
            row_data = [self.session_id, str(label)] + [f"{val:.6f}" for val in features]
            with open(self.output_csv, "a", encoding="utf-8") as f:
                f.write(",".join(row_data) + "\n")

            self.class_counts[label] += 1
            self.session_samples_count += 1
            return True
        except Exception as e:
            print(f"[DatasetCollector] Error saving sample: {e}")
            return False

    def draw_hud(
        self,
        frame: np.ndarray,
        hand_count: int,
        sample_saved_flash: bool,
    ) -> np.ndarray:
        """Draw statistics, counts, and interactive instructions on the frame."""
        h, w, _ = frame.shape

        # Semi-transparent top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 110), (20, 20, 20), -1)
        # Side panel for class counts
        cv2.rectangle(overlay, (0, 110), (220, h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Status text
        status_str = "RECORDING" if self.is_recording else "PAUSED"
        status_color = (0, 0, 255) if self.is_recording else (120, 120, 120)

        cv2.putText(
            frame,
            f"CLASS: {self.selected_class}",
            (15, 40),
            cv2.FONT_HERSHEY_DUPLEX,
            1.1,
            (0, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"STATUS: {status_str}",
            (240, 40),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            status_color,
            2,
        )

        hands_color = (0, 255, 0) if hand_count > 0 else (0, 0, 255)
        cv2.putText(
            frame,
            f"Hands Detected: {hand_count}",
            (560, 40),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            hands_color,
            2,
        )

        cv2.putText(
            frame,
            "Keys: [0-9, T=10] Select | [SPACE] Toggle Rec | [S] Single | [Q] Quit",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
        )

        # Class counts table in side panel
        y_offset = 140
        cv2.putText(
            frame,
            "Class Samples:",
            (15, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        y_offset += 25

        for cls_id in range(11):
            count = self.class_counts[cls_id]
            is_active = (cls_id == self.selected_class)
            color = (0, 255, 255) if is_active else (180, 180, 180)
            prefix = ">> " if is_active else "   "
            cv2.putText(
                frame,
                f"{prefix}Class {cls_id:2d}: {count:4d}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2 if is_active else 1,
            )
            y_offset += 26

        cv2.putText(
            frame,
            f"Session: +{self.session_samples_count}",
            (15, y_offset + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 100),
            2,
        )

        # Green indicator border when recording / saving
        if sample_saved_flash:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 255, 0), 6)

        return frame

    def run(self) -> None:
        """Run the interactive data collection loop."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"[DatasetCollector] Error: Unable to open webcam (index {self.camera_index}).")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n" + "=" * 60)
        print(" GestureFolder – Hand Gesture Data Collection")
        print("=" * 60)
        print(f" Saving dataset to: {self.output_csv}")
        print(" Controls:")
        print("  0-9  : Select finger count class 0 through 9")
        print("  T    : Select finger count class 10")
        print("  SPACE: Toggle continuous recording on/off")
        print("  S    : Capture a single sample")
        print("  Q/ESC: Exit and save")
        print("=" * 60 + "\n")

        window_name = "GestureFolder - Dataset Collector"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("[DatasetCollector] Warning: Empty frame received from webcam.")
                    time.sleep(0.05)
                    continue

                # Mirror frame for natural interaction
                frame = cv2.flip(frame, 1)

                # Detect hands and render skeletons
                annotated_frame, results = self.detector.find_hands(frame, draw=True)

                # Extract normalized 126-D features
                features = None
                hand_count = 0
                if results and results.multi_hand_landmarks:
                    features, hand_count = FeatureExtractor.extract_features(
                        results.multi_hand_landmarks,
                        results.multi_handedness,
                    )

                sample_saved_flash = False
                now = time.time()

                # Continuous capture logic
                if self.is_recording and features is not None and hand_count > 0:
                    if (now - self.last_capture_time) >= CAPTURE_INTERVAL_SEC:
                        if self.save_sample(features, self.selected_class):
                            self.last_capture_time = now
                            sample_saved_flash = True

                # Draw HUD
                display_frame = self.draw_hud(annotated_frame, hand_count, sample_saved_flash)
                cv2.imshow(window_name, display_frame)

                # Process keyboard inputs
                key = cv2.waitKey(1) & 0xFF

                # Quit controls
                if key in (ord("q"), ord("Q"), 27):  # 27 = ESC
                    print("\n[DatasetCollector] Exiting collector. Preserving all collected data.")
                    break

                # Class selection: 0-9
                elif ord("0") <= key <= ord("9"):
                    self.selected_class = key - ord("0")
                    print(f"[DatasetCollector] Selected Class: {self.selected_class}")

                # Class 10: 't' or 'T'
                elif key in (ord("t"), ord("T")):
                    self.selected_class = 10
                    print(f"[DatasetCollector] Selected Class: 10")

                # Toggle continuous recording: SPACE
                elif key == 32:  # Spacebar
                    self.is_recording = not self.is_recording
                    state = "RECORDING" if self.is_recording else "PAUSED"
                    print(f"[DatasetCollector] Continuous capture: {state} for class {self.selected_class}")

                # Single sample capture: 's' or 'S'
                elif key in (ord("s"), ord("S")):
                    if features is not None and hand_count > 0:
                        self.save_sample(features, self.selected_class)
                        self.last_capture_time = now
                        print(f"[DatasetCollector] Captured single sample for class {self.selected_class}")
                    else:
                        print("[DatasetCollector] Cannot capture: No valid hand detected in frame.")

        finally:
            cap.release()
            self.detector.close()
            cv2.destroyAllWindows()
            print(f"[DatasetCollector] Total samples in dataset: {sum(self.class_counts.values())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect hand gesture dataset for GestureFolder")
    parser.add_argument("--output", type=str, default=DEFAULT_DATASET_FILE, help="Path to output CSV")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    args = parser.parse_args()

    collector = DatasetCollector(output_csv=args.output, camera_index=args.camera)
    collector.run()
