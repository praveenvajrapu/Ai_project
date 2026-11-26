"""
Unit Tests for FeatureExtractor and Classifier Dimension Validation.

Tests:
6. Missing hand detection handling (None returned, count=0).
7. Single-hand and Two-hand feature extraction.
8. Incorrect feature dimension handling.
"""

import os
import unittest
import sys
import numpy as np

# Ensure utils directory is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.feature_extractor import (
    FeatureExtractor,
    TOTAL_FEATURES,
    FEATURES_PER_HAND,
    get_feature_names,
)
from utils.gesture_classifier import GestureClassifier


def create_dummy_hand_landmarks(offset_x: float = 0.5, offset_y: float = 0.5):
    """Create 21 mock landmarks with valid geometry."""
    landmarks = []
    for i in range(21):
        landmarks.append({
            "x": offset_x + (i * 0.01),
            "y": offset_y - (i * 0.02),
            "z": 0.0,
        })
    return landmarks


class TestFeatureExtractor(unittest.TestCase):
    """Test suite for FeatureExtractor and dimension validation."""

    def test_feature_names_count(self):
        """Verify exactly 126 feature column names are generated."""
        names = get_feature_names()
        self.assertEqual(len(names), 126)
        self.assertEqual(len(names), TOTAL_FEATURES)
        self.assertTrue(names[0].startswith("left_lm0_"))
        self.assertTrue(names[63].startswith("right_lm0_"))

    def test_missing_hand_detection(self):
        """Test missing hand detection returns (None, 0). Never treat missing hand as gesture."""
        # Empty list
        features, count = FeatureExtractor.extract_features([])
        self.assertIsNone(features)
        self.assertEqual(count, 0)

        # None input
        features_none, count_none = FeatureExtractor.extract_features(None)
        self.assertIsNone(features_none)
        self.assertEqual(count_none, 0)

    def test_single_right_hand_feature_extraction(self):
        """Test single right hand extraction populates right slot and zero-fills left slot."""
        right_lms = create_dummy_hand_landmarks(offset_x=0.6)
        handedness = [{"label": "Right"}]

        features, count = FeatureExtractor.extract_features([right_lms], handedness)

        self.assertIsNotNone(features)
        self.assertEqual(count, 1)
        self.assertEqual(len(features), TOTAL_FEATURES)  # 126

        # Left slot (0..62) must be all zeros
        left_slot = features[:FEATURES_PER_HAND]
        self.assertTrue(np.all(left_slot == 0.0))

        # Right slot (63..125) must have non-zero normalized features
        right_slot = features[FEATURES_PER_HAND:]
        self.assertFalse(np.all(right_slot == 0.0))

    def test_single_left_hand_feature_extraction(self):
        """Test single left hand extraction populates left slot and zero-fills right slot."""
        left_lms = create_dummy_hand_landmarks(offset_x=0.3)
        handedness = [{"label": "Left"}]

        features, count = FeatureExtractor.extract_features([left_lms], handedness)

        self.assertIsNotNone(features)
        self.assertEqual(count, 1)
        self.assertEqual(len(features), TOTAL_FEATURES)  # 126

        # Left slot (0..62) must have values
        left_slot = features[:FEATURES_PER_HAND]
        self.assertFalse(np.all(left_slot == 0.0))

        # Right slot (63..125) must be all zeros
        right_slot = features[FEATURES_PER_HAND:]
        self.assertTrue(np.all(right_slot == 0.0))

    def test_two_hand_feature_extraction(self):
        """Test two hands fill both 63-feature slots for a complete 126-D vector."""
        lms_left = create_dummy_hand_landmarks(offset_x=0.25)
        lms_right = create_dummy_hand_landmarks(offset_x=0.75)
        handedness = [{"label": "Left"}, {"label": "Right"}]

        features, count = FeatureExtractor.extract_features([lms_left, lms_right], handedness)

        self.assertIsNotNone(features)
        self.assertEqual(count, 2)
        self.assertEqual(len(features), 126)

        left_slot = features[:FEATURES_PER_HAND]
        right_slot = features[FEATURES_PER_HAND:]

        self.assertFalse(np.all(left_slot == 0.0))
        self.assertFalse(np.all(right_slot == 0.0))

    def test_incorrect_feature_dimensions_classifier_rejection(self):
        """Test that the classifier rejects feature vectors with incorrect dimensions."""
        classifier = GestureClassifier("gesture_model.pkl")
        if not classifier.is_loaded:
            self.skipTest("Trained model not yet loaded")

        # Wrong length: 63 instead of 126
        pred_wrong, conf_wrong = classifier.predict(np.zeros(63))
        self.assertIsNone(pred_wrong)
        self.assertEqual(conf_wrong, 0.0)

        # Wrong length: 200 instead of 126
        pred_200, conf_200 = classifier.predict(np.zeros(200))
        self.assertIsNone(pred_200)
        self.assertEqual(conf_200, 0.0)

        # None input
        pred_none, conf_none = classifier.predict(None)
        self.assertIsNone(pred_none)
        self.assertEqual(conf_none, 0.0)


if __name__ == "__main__":
    unittest.main()
