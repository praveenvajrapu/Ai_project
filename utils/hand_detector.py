"""
Hand Detection Module using MediaPipe Hands / Tasks.

Detects up to two hands, visualizes skeletal landmarks with OpenCV,
and extracts coordinate landmarks for feature processing.
Supports both modern MediaPipe Tasks (HandLandmarker) and legacy solutions.
"""

import os
from typing import Tuple, Optional, Any, List
import numpy as np
import cv2

from .resource_utils import get_resource_path

# Standard hand skeletal connections (21 landmarks)
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm knuckles
    (5, 9), (9, 13), (13, 17)
]


class LandmarkPoint:
    """Represents a single 3D landmark coordinate."""
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self) -> str:
        return f"LandmarkPoint(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f})"


class HandClassification:
    """Represents hand classification metadata."""
    __slots__ = ("label", "score")

    def __init__(self, label: str, score: float = 1.0):
        self.label = str(label)
        self.score = float(score)


class HandednessItem:
    """Wrapper matching MediaPipe handedness structure."""
    __slots__ = ("classification",)

    def __init__(self, label: str, score: float = 1.0):
        self.classification = [HandClassification(label, score)]


class DetectionResults:
    """Uniform container for hand landmark detection results."""
    def __init__(
        self,
        multi_hand_landmarks: Optional[List[List[Any]]] = None,
        multi_handedness: Optional[List[Any]] = None,
    ):
        self.multi_hand_landmarks = multi_hand_landmarks or []
        self.multi_handedness = multi_handedness or []


class HandDetector:
    """
    Wrapper around MediaPipe for robust webcam-based hand tracking.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[str] = None,
    ):
        self.static_image_mode = static_image_mode
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self._detector_type = None
        self._landmarker = None
        self._legacy_hands = None

        self._init_detector(model_path)

    def _find_task_model_path(self, user_path: Optional[str] = None) -> Optional[str]:
        """Find the hand_landmarker.task model file."""
        candidates = []
        if user_path:
            candidates.append(user_path)
            candidates.append(get_resource_path(user_path))

        curr_dir = os.path.abspath(os.path.dirname(__file__))
        candidates.extend([
            get_resource_path("hand_landmarker.task"),
            get_resource_path("models/hand_landmarker.task"),
            os.path.join(curr_dir, "hand_landmarker.task"),
            os.path.join(curr_dir, "..", "hand_landmarker.task"),
            os.path.join(curr_dir, "..", "models", "hand_landmarker.task"),
            "hand_landmarker.task",
            os.path.join("models", "hand_landmarker.task"),
        ])

        for path in candidates:
            if path and os.path.exists(path) and os.path.isfile(path):
                return os.path.abspath(path)
        return None

    def _init_detector(self, model_path: Optional[str] = None) -> None:
        """Initialize either MediaPipe Tasks or Legacy Hands."""
        import mediapipe as mp

        # Try Tasks API first
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            task_model = self._find_task_model_path(model_path)
            if task_model:
                try:
                    BaseOptions = mp.tasks.BaseOptions
                    HandLandmarker = mp.tasks.vision.HandLandmarker
                    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
                    VisionRunningMode = mp.tasks.vision.RunningMode

                    options = HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=task_model),
                        running_mode=VisionRunningMode.IMAGE,
                        num_hands=self.max_num_hands,
                        min_hand_detection_confidence=self.min_detection_confidence,
                        min_tracking_confidence=self.min_tracking_confidence,
                    )
                    self._landmarker = HandLandmarker.create_from_options(options)
                    self._detector_type = "tasks"
                    return
                except Exception as e:
                    print(f"[HandDetector] Tasks init warning: {e}")

        # Try legacy solutions API
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                mp_hands = mp.solutions.hands
                self._legacy_hands = mp_hands.Hands(
                    static_image_mode=self.static_image_mode,
                    max_num_hands=self.max_num_hands,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._detector_type = "solutions"
                return
            except Exception as e:
                print(f"[HandDetector] Legacy solutions init warning: {e}")

        raise RuntimeError(
            "Could not initialize MediaPipe hand detection. "
            "Please ensure 'hand_landmarker.task' exists in the workspace or models/ folder."
        )

    def find_hands(
        self,
        image: np.ndarray,
        draw: bool = True,
    ) -> Tuple[np.ndarray, DetectionResults]:
        """
        Detect hands in the provided BGR image and optionally draw landmarks.

        Args:
            image: OpenCV BGR image frame (H x W x 3).
            draw: Whether to render landmark skeletons onto the image.

        Returns:
            Tuple of (annotated_image: np.ndarray, results: DetectionResults)
        """
        h, w, _ = image.shape
        parsed_landmarks: List[List[LandmarkPoint]] = []
        parsed_handedness: List[HandednessItem] = []

        if self._detector_type == "tasks" and self._landmarker is not None:
            import mediapipe as mp
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            raw_result = self._landmarker.detect(mp_img)

            if raw_result and raw_result.hand_landmarks:
                for hand_lms in raw_result.hand_landmarks:
                    pts = [LandmarkPoint(lm.x, lm.y, lm.z) for lm in hand_lms]
                    parsed_landmarks.append(pts)

                if raw_result.handedness:
                    for h_cat in raw_result.handedness:
                        if len(h_cat) > 0:
                            lbl = h_cat[0].display_name or h_cat[0].category_name or "Right"
                            score = float(h_cat[0].score)
                            parsed_handedness.append(HandednessItem(lbl, score))
                        else:
                            parsed_handedness.append(HandednessItem("Right", 1.0))

        elif self._detector_type == "solutions" and self._legacy_hands is not None:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            raw_result = self._legacy_hands.process(image_rgb)
            image_rgb.flags.writeable = True

            if raw_result and raw_result.multi_hand_landmarks:
                for hand_lms in raw_result.multi_hand_landmarks:
                    pts = [LandmarkPoint(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]
                    parsed_landmarks.append(pts)

                if raw_result.multi_handedness:
                    for h_item in raw_result.multi_handedness:
                        lbl = h_item.classification[0].label
                        score = float(h_item.classification[0].score)
                        parsed_handedness.append(HandednessItem(lbl, score))

        results = DetectionResults(parsed_landmarks, parsed_handedness)

        # Draw skeletons using native OpenCV
        if draw and parsed_landmarks:
            for hand_lms in parsed_landmarks:
                pixel_coords = []
                for pt in hand_lms:
                    cx = int(min(max(0, pt.x * w), w - 1))
                    cy = int(min(max(0, pt.y * h), h - 1))
                    pixel_coords.append((cx, cy))

                # Draw skeleton bones
                for start_idx, end_idx in HAND_CONNECTIONS:
                    if start_idx < len(pixel_coords) and end_idx < len(pixel_coords):
                        cv2.line(
                            image,
                            pixel_coords[start_idx],
                            pixel_coords[end_idx],
                            (0, 220, 255),  # Cyan-gold bones
                            2,
                            cv2.LINE_AA,
                        )

                # Draw joint landmarks
                for idx, (cx, cy) in enumerate(pixel_coords):
                    color = (0, 255, 0) if idx in (4, 8, 12, 16, 20) else (255, 0, 128)
                    radius = 4 if idx in (4, 8, 12, 16, 20) else 3
                    cv2.circle(image, (cx, cy), radius, color, -1, cv2.LINE_AA)
                    cv2.circle(image, (cx, cy), radius + 1, (255, 255, 255), 1, cv2.LINE_AA)

        return image, results

    def close(self) -> None:
        """Release underlying detector resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

        if self._legacy_hands is not None:
            try:
                self._legacy_hands.close()
            except Exception:
                pass
            self._legacy_hands = None

    def __del__(self) -> None:
        self.close()
