"""
Unit Tests for StabilityManager and Anti-Jitter System.

Tests:
5. Zero-finger neutral state handling.
9. Low-confidence prediction rejection.
10. Stability timer reset on gesture change or low confidence.
11. Successful gesture locking after hold duration and frame count.
14. Neutral-state gating between consecutive selections.
"""

import os
import unittest
import sys

# Ensure utils directory is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.stability_manager import StabilityManager


class TestStabilityManager(unittest.TestCase):
    """Test suite for StabilityManager."""

    def setUp(self):
        """Create fresh stability manager with controlled settings."""
        self.hold_seconds = 1.0
        self.hold_frames = 10
        self.confidence_threshold = 0.80
        self.sm = StabilityManager(
            hold_seconds=self.hold_seconds,
            hold_frames=self.hold_frames,
            confidence_threshold=self.confidence_threshold,
        )

    def test_zero_finger_neutral_state(self):
        """Test class 0 is treated as idle neutral state and does not trigger folder locks."""
        # Hold class 0 for 50 frames and 3 seconds
        state = None
        for i in range(50):
            state = self.sm.update(
                predicted_class=0,
                confidence=0.95,
                hands_detected=True,
                current_time=100.0 + (i * 0.1),
            )

        self.assertIsNotNone(state)
        self.assertTrue(state["is_neutral"])
        self.assertFalse(state["is_locked"])
        self.assertIsNone(state["locked_class"])
        self.assertEqual(state["progress"], 0.0)
        self.assertEqual(state["status"], "Neutral Gesture (Idle)")

    def test_low_confidence_rejection_and_reset(self):
        """Test predictions with confidence below threshold are rejected."""
        # Update with low confidence 0.65 (< 0.80 threshold)
        state = self.sm.update(
            predicted_class=3,
            confidence=0.65,
            hands_detected=True,
            current_time=100.0,
        )

        self.assertFalse(state["is_locked"])
        self.assertEqual(state["progress"], 0.0)
        self.assertIn("Low confidence", state["status"])

    def test_stability_timer_reset_on_gesture_change(self):
        """Test that changing gesture resets timer and frame progress."""
        t = 100.0
        # Start stabilizing gesture 2 for 8 frames
        for i in range(8):
            self.sm.update(
                predicted_class=2,
                confidence=0.90,
                hands_detected=True,
                current_time=t + (i * 0.1),
            )

        # Switch suddenly to gesture 5
        switch_state = self.sm.update(
            predicted_class=5,
            confidence=0.90,
            hands_detected=True,
            current_time=t + 0.8,
        )

        self.assertEqual(switch_state["candidate_class"], 5)
        self.assertFalse(switch_state["is_locked"])
        self.assertEqual(switch_state["progress"], 0.0)
        self.assertIn("Stabilizing", switch_state["status"])

    def test_successful_gesture_lock(self):
        """Test gesture locks when held consistently for duration and frame count."""
        t_start = 100.0
        locked_state = None

        # Simulate 15 frames over 1.5 seconds (exceeding 1.0s and 10 frames)
        for i in range(15):
            curr_t = t_start + (i * 0.11)
            locked_state = self.sm.update(
                predicted_class=4,
                confidence=0.92,
                hands_detected=True,
                current_time=curr_t,
            )

        self.assertIsNotNone(locked_state)
        self.assertTrue(locked_state["is_locked"])
        self.assertEqual(locked_state["locked_class"], 4)
        self.assertEqual(locked_state["progress"], 1.0)
        self.assertEqual(locked_state["status"], "Locked: Gesture 4")

    def test_neutral_state_gating_after_action(self):
        """
        Test that after unlock_and_require_neutral(), new gestures are rejected
        until a neutral gesture (0) or hand removal is observed.
        """
        # Lock gesture 3
        for i in range(15):
            self.sm.update(
                predicted_class=3,
                confidence=0.90,
                hands_detected=True,
                current_time=100.0 + (i * 0.1),
            )

        self.assertTrue(self.sm.is_locked)

        # Dialog finishes: unlock and require neutral
        self.sm.unlock_and_require_neutral()
        self.assertFalse(self.sm.is_locked)
        self.assertTrue(self.sm.awaiting_neutral_reset)

        # User is still showing gesture 3
        state_still_3 = self.sm.update(
            predicted_class=3,
            confidence=0.90,
            hands_detected=True,
            current_time=102.0,
        )
        self.assertFalse(state_still_3["is_locked"])
        self.assertTrue(state_still_3["awaiting_neutral"])
        self.assertIn("Show neutral fist", state_still_3["status"])

        # User shows neutral fist (0)
        state_neutral = self.sm.update(
            predicted_class=0,
            confidence=0.92,
            hands_detected=True,
            current_time=102.5,
        )
        self.assertTrue(state_neutral["is_neutral"])
        self.assertFalse(self.sm.awaiting_neutral_reset)

        # Now user shows gesture 2: should start stabilizing normally!
        state_new = self.sm.update(
            predicted_class=2,
            confidence=0.90,
            hands_detected=True,
            current_time=103.0,
        )
        self.assertEqual(state_new["candidate_class"], 2)
        self.assertFalse(state_new["awaiting_neutral"])


if __name__ == "__main__":
    unittest.main()
