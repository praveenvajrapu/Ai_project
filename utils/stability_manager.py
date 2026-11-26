"""
Gesture Stability and Anti-Jitter System.

Applies temporal smoothing, confidence gating, and hold-duration tracking
to ensure gesture selections are intentional and stable before triggering actions.
Also enforces neutral-state gating (class 0 or hand removal) between selections.
"""

import time
from typing import Optional, Dict, Any


class StabilityManager:
    """
    Tracks predicted hand gestures over consecutive frames and elapsed time.
    Locks a gesture only when held consistently above the confidence threshold
    for the configured duration and frame count.
    """

    def __init__(
        self,
        hold_seconds: float = 0.5,
        hold_frames: int = 5,
        confidence_threshold: float = 0.65,
    ):
        self.hold_seconds = float(hold_seconds)
        self.hold_frames = int(hold_frames)
        self.confidence_threshold = float(confidence_threshold)

        # Internal state
        self.current_candidate: Optional[int] = None
        self.candidate_start_time: float = 0.0
        self.candidate_frame_count: int = 0
        self.is_locked: bool = False
        self.locked_class: Optional[int] = None

        # Neutral state enforcement (must show fist or remove hand before next trigger)
        self.awaiting_neutral_reset: bool = False

    def update(
        self,
        predicted_class: Optional[int],
        confidence: float,
        hands_detected: bool,
        current_time: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Update the stability tracker with the latest frame prediction.

        Args:
            predicted_class: Predicted finger count (0 to 10) or None if no prediction.
            confidence: Prediction confidence (0.0 to 1.0).
            hands_detected: Whether at least one hand is detected in the frame.
            current_time: Optional timestamp (seconds), defaults to time.time().

        Returns:
            Dictionary containing:
                - candidate_class: Optional[int]
                - confidence: float
                - progress: float (0.0 to 1.0)
                - is_locked: bool
                - locked_class: Optional[int]
                - is_neutral: bool
                - status: str
                - awaiting_neutral: bool
        """
        now = time.time() if current_time is None else current_time

        # If already locked, maintain locked state until explicit reset
        if self.is_locked:
            return {
                "candidate_class": self.locked_class,
                "confidence": confidence,
                "progress": 1.0,
                "is_locked": True,
                "locked_class": self.locked_class,
                "is_neutral": False,
                "status": f"Locked: Gesture {self.locked_class}",
                "awaiting_neutral": self.awaiting_neutral_reset,
            }

        # Case 1: No hand detected in frame
        if not hands_detected or predicted_class is None:
            # Hand removal resets candidate tracking and satisfies neutral reset condition
            self.reset_candidate()
            if self.awaiting_neutral_reset:
                self.awaiting_neutral_reset = False

            return {
                "candidate_class": None,
                "confidence": 0.0,
                "progress": 0.0,
                "is_locked": False,
                "locked_class": None,
                "is_neutral": False,
                "status": "No hand detected",
                "awaiting_neutral": False,
            }

        # Case 2: Hand detected but confidence is below threshold
        if confidence < self.confidence_threshold:
            self.reset_candidate()
            return {
                "candidate_class": None,
                "confidence": confidence,
                "progress": 0.0,
                "is_locked": False,
                "locked_class": None,
                "is_neutral": False,
                "status": f"Low confidence ({int(confidence * 100)}% < {int(self.confidence_threshold * 100)}%)",
                "awaiting_neutral": self.awaiting_neutral_reset,
            }

        # Case 3: Zero-finger neutral state (fist)
        if predicted_class == 0:
            self.reset_candidate()
            # Showing neutral fist satisfies the reset condition
            self.awaiting_neutral_reset = False

            return {
                "candidate_class": 0,
                "confidence": confidence,
                "progress": 0.0,
                "is_locked": False,
                "locked_class": None,
                "is_neutral": True,
                "status": "Neutral Gesture (Idle)",
                "awaiting_neutral": False,
            }

        # Case 4: Awaiting neutral reset (dialog just closed; must reset before triggering again)
        if self.awaiting_neutral_reset:
            self.reset_candidate()
            return {
                "candidate_class": predicted_class,
                "confidence": confidence,
                "progress": 0.0,
                "is_locked": False,
                "locked_class": None,
                "is_neutral": False,
                "status": "Show neutral fist (0) or remove hands to select next folder",
                "awaiting_neutral": True,
            }

        # Case 5: Valid gesture (classes 1 to 10)
        if predicted_class != self.current_candidate:
            # New candidate detected: reset stability timer
            self.current_candidate = predicted_class
            self.candidate_start_time = now
            self.candidate_frame_count = 1
            progress = 0.0
            status = f"Detected: {predicted_class} (Stabilizing...)"
        else:
            # Consistent candidate
            self.candidate_frame_count += 1
            elapsed = max(0.0, now - self.candidate_start_time)

            time_ratio = min(1.0, elapsed / self.hold_seconds) if self.hold_seconds > 0 else 1.0
            frame_ratio = min(1.0, self.candidate_frame_count / self.hold_frames) if self.hold_frames > 0 else 1.0

            # Progress depends on both time and frame count
            progress = min(time_ratio, frame_ratio)

            if elapsed >= self.hold_seconds and self.candidate_frame_count >= self.hold_frames:
                self.is_locked = True
                self.locked_class = self.current_candidate
                progress = 1.0
                status = f"Locked: Gesture {self.locked_class}"
            else:
                pct = int(progress * 100)
                status = f"Hold your hand steady... ({pct}%)"

        return {
            "candidate_class": self.current_candidate,
            "confidence": confidence,
            "progress": progress,
            "is_locked": self.is_locked,
            "locked_class": self.locked_class,
            "is_neutral": False,
            "status": status,
            "awaiting_neutral": False,
        }

    def reset_candidate(self) -> None:
        """Reset current candidate timer and frame counter."""
        self.current_candidate = None
        self.candidate_start_time = 0.0
        self.candidate_frame_count = 0

    def unlock_and_require_neutral(self) -> None:
        """
        Unlock detection after an action (Yes or Cancel in dialog),
        requiring neutral state or hand removal before next selection.
        """
        self.is_locked = False
        self.locked_class = None
        self.reset_candidate()
        self.awaiting_neutral_reset = True

    def reset_all(self) -> None:
        """Complete reset of all state."""
        self.is_locked = False
        self.locked_class = None
        self.reset_candidate()
        self.awaiting_neutral_reset = False
