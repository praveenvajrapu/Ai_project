"""
Feature Extraction for Hand Landmarks.

Extracts a consistent, fixed-size 126-feature representation from 1 or 2 hands.
Each hand provides 21 landmarks x 3 coordinates (X, Y, Z) = 63 features.
Features are normalized relative to the wrist and scaled by palm size.
Maintains consistent left/right hand ordering and zero-fills missing hands.
"""

import math
from typing import List, Optional, Tuple, Any
import numpy as np


NUM_LANDMARKS_PER_HAND = 21
COORDINATES_PER_LANDMARK = 3
FEATURES_PER_HAND = NUM_LANDMARKS_PER_HAND * COORDINATES_PER_LANDMARK  # 63
TOTAL_FEATURES = FEATURES_PER_HAND * 2  # 126: Left hand (0..62) + Right hand (63..125)

# Reference landmark indices
WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9


def get_feature_names() -> List[str]:
    """
    Generate the 126 feature column names for dataset CSV and model metadata.

    Returns:
        List of 126 column header strings.
    """
    names = []
    for side in ("left", "right"):
        for lm_idx in range(NUM_LANDMARKS_PER_HAND):
            for axis in ("x", "y", "z"):
                names.append(f"{side}_lm{lm_idx}_{axis}")
    return names


class FeatureExtractor:
    """
    Extracts and normalizes hand landmark coordinates into fixed-size feature vectors.
    """

    @staticmethod
    def _get_landmark_xyz(landmark: Any) -> Tuple[float, float, float]:
        """Extract (x, y, z) from MediaPipe landmark object or sequence/dict."""
        if hasattr(landmark, "x") and hasattr(landmark, "y") and hasattr(landmark, "z"):
            return float(landmark.x), float(landmark.y), float(landmark.z)
        if isinstance(landmark, dict):
            return float(landmark.get("x", 0.0)), float(landmark.get("y", 0.0)), float(landmark.get("z", 0.0))
        if isinstance(landmark, (list, tuple, np.ndarray)) and len(landmark) >= 3:
            return float(landmark[0]), float(landmark[1]), float(landmark[2])
        return 0.0, 0.0, 0.0

    @classmethod
    def normalize_single_hand(cls, landmarks: Any) -> np.ndarray:
        """
        Normalize 21 landmarks of a single hand:
        1. Translate relative to wrist (landmark 0).
        2. Scale by Euclidean distance from wrist (0) to middle finger MCP (9).
        3. Fallback to 1.0 if scale distance is zero or near-zero.

        Args:
            landmarks: Sequence of 21 landmarks.

        Returns:
            np.ndarray of shape (63,), dtype float32.
        """
        raw_coords = []
        for i in range(NUM_LANDMARKS_PER_HAND):
            if i < len(landmarks):
                raw_coords.append(cls._get_landmark_xyz(landmarks[i]))
            else:
                raw_coords.append((0.0, 0.0, 0.0))

        # Wrist position
        wrist_x, wrist_y, wrist_z = raw_coords[WRIST_INDEX]

        # Calculate palm scale (wrist to middle finger MCP)
        mid_mcp_x, mid_mcp_y, mid_mcp_z = raw_coords[MIDDLE_MCP_INDEX]
        dx = mid_mcp_x - wrist_x
        dy = mid_mcp_y - wrist_y
        dz = mid_mcp_z - wrist_z
        scale = math.sqrt(dx * dx + dy * dy + dz * dz)

        # Fallback scale if wrist and MCP overlap or degenerate
        if scale < 1e-4:
            # Fallback to maximum distance from wrist across all landmarks
            max_d = 0.0
            for x, y, z in raw_coords:
                d = math.sqrt((x - wrist_x) ** 2 + (y - wrist_y) ** 2 + (z - wrist_z) ** 2)
                if d > max_d:
                    max_d = d
            scale = max_d if max_d > 1e-4 else 1.0

        # Build 63 normalized features
        features = np.zeros(FEATURES_PER_HAND, dtype=np.float32)
        idx = 0
        for x, y, z in raw_coords:
            features[idx] = (x - wrist_x) / scale
            features[idx + 1] = (y - wrist_y) / scale
            features[idx + 2] = (z - wrist_z) / scale
            idx += 3

        return features

    @classmethod
    def extract_features(
        cls,
        multi_hand_landmarks: Optional[List[Any]],
        multi_handedness: Optional[List[Any]] = None,
    ) -> Tuple[Optional[np.ndarray], int]:
        """
        Extract the fixed 126-feature vector from detected hands.

        Slot 0 (indices 0..62): Left hand features
        Slot 1 (indices 63..125): Right hand features

        If only one hand is detected, the missing hand's slot is zero-filled.
        If zero hands are detected, returns (None, 0) to ensure missing hands
        are never treated as a valid gesture.

        Args:
            multi_hand_landmarks: List of hand landmark collections from MediaPipe.
            multi_handedness: List of handedness classifications from MediaPipe.

        Returns:
            Tuple of (feature_vector: Optional[np.ndarray of shape (126,)], hand_count: int)
        """
        if not multi_hand_landmarks or len(multi_hand_landmarks) == 0:
            return None, 0

        left_features = np.zeros(FEATURES_PER_HAND, dtype=np.float32)
        right_features = np.zeros(FEATURES_PER_HAND, dtype=np.float32)

        hand_count = min(len(multi_hand_landmarks), 2)

        # Resolve handedness labels for each hand
        hand_labels: List[str] = []
        wrist_xs: List[float] = []

        for i in range(hand_count):
            # Determine label
            label = "Right"  # default
            if multi_handedness and i < len(multi_handedness):
                h_item = multi_handedness[i]
                if hasattr(h_item, "classification") and len(h_item.classification) > 0:
                    label = h_item.classification[0].label
                elif isinstance(h_item, dict) and "label" in h_item:
                    label = h_item["label"]

            # Note: In selfie / mirrored camera views, MediaPipe inverted handedness can occur;
            # store wrist X to resolve conflicts
            wx, _, _ = cls._get_landmark_xyz(multi_hand_landmarks[i][WRIST_INDEX])
            hand_labels.append(label)
            wrist_xs.append(wx)

        # If two hands have the exact same label, resolve using horizontal screen position
        if hand_count == 2 and hand_labels[0] == hand_labels[1]:
            if wrist_xs[0] <= wrist_xs[1]:
                hand_labels[0] = "Left"
                hand_labels[1] = "Right"
            else:
                hand_labels[0] = "Right"
                hand_labels[1] = "Left"

        # Normalize and populate slots
        for i in range(hand_count):
            norm_features = cls.normalize_single_hand(multi_hand_landmarks[i])
            if hand_labels[i].lower() == "left":
                left_features = norm_features
            else:
                right_features = norm_features

        combined = np.concatenate([left_features, right_features]).astype(np.float32)
        return combined, hand_count

    @staticmethod
    def create_empty_vector() -> np.ndarray:
        """Create a zeroed 126-feature vector."""
        return np.zeros(TOTAL_FEATURES, dtype=np.float32)
