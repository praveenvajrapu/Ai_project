"""
System B: Landmark-Based Image Gesture Controller.

Operates independently from the ML finger-count classifier.
Uses raw 21-point hand landmark geometry, distance metrics, and temporal movement tracking
to control:
- Swipe Left (previous image) and Swipe Right (next image).
- Two-hand Zoom In / Zoom Out.
- One-hand Pinch and Pan.
- Open Palm Reset.
- Thumbs Up Random Image.
"""

import math
import time
from typing import List, Tuple, Optional, Dict, Any
from collections import deque


# Landmark Constants
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


class ImageGestureController:
    """
    Independent gesture recognition engine for image manipulation and navigation.
    Supports temporal hand movement tracking for swipes, distance calculations for zoom,
    pinch tracking for panning, and pose detection for reset / random image.
    """

    def __init__(
        self,
        swipe_min_distance: float = 0.10,
        swipe_cooldown: float = 0.45,
        zoom_sensitivity: float = 2.8,
        pan_sensitivity: float = 950.0,
        discrete_cooldown: float = 0.6,
        neutral_release_time: float = 0.15,
    ):
        self.swipe_min_distance = float(swipe_min_distance)
        self.swipe_cooldown = float(swipe_cooldown)
        self.zoom_sensitivity = float(zoom_sensitivity)
        self.pan_sensitivity = float(pan_sensitivity)
        self.discrete_cooldown = float(discrete_cooldown)
        self.neutral_release_time = float(neutral_release_time)

        # Two-hand distance tracking
        self._prev_two_hand_distance: Optional[float] = None

        # Pinch & Pan tracking
        self._prev_pinch_midpoint: Optional[Tuple[float, float]] = None

        # Temporal swipe tracking (timestamp, x_coord)
        self._hand_trajectory = deque(maxlen=25)
        self._last_swipe_time: float = 0.0
        self._swipe_lock: bool = False  # Requires returning to neutral velocity before re-triggering
        self._last_discrete_action_time: float = 0.0

        # Debounce / Hold state
        self._open_palm_start_time: float = 0.0
        self._thumbs_up_start_time: float = 0.0

    def reset_tracking(self) -> None:
        """Reset historical positions, trajectory buffers, and swipe states."""
        self._prev_two_hand_distance = None
        self._prev_pinch_midpoint = None
        self._hand_trajectory.clear()
        self._swipe_lock = False
        self._open_palm_start_time = 0.0
        self._thumbs_up_start_time = 0.0

    @staticmethod
    def _get_xyz(lm: Any) -> Tuple[float, float, float]:
        """Extract (x, y, z) from landmark object or dict."""
        if hasattr(lm, "x") and hasattr(lm, "y") and hasattr(lm, "z"):
            return float(lm.x), float(lm.y), float(lm.z)
        if isinstance(lm, dict):
            return float(lm.get("x", 0.0)), float(lm.get("y", 0.0)), float(lm.get("z", 0.0))
        if isinstance(lm, (list, tuple)) and len(lm) >= 3:
            return float(lm[0]), float(lm[1]), float(lm[2])
        return 0.0, 0.0, 0.0

    @staticmethod
    def _dist_2d(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
        """2D Euclidean distance in normalized coordinates."""
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    @classmethod
    def _get_palm_scale(cls, hand_lms: List[Any]) -> float:
        """Estimate palm anatomical scale from wrist (0) to middle MCP (9)."""
        w = cls._get_xyz(hand_lms[WRIST])
        m_mcp = cls._get_xyz(hand_lms[MIDDLE_MCP])
        scale = cls._dist_2d(w, m_mcp)
        return scale if scale > 0.05 else 0.2

    @classmethod
    def is_fist_neutral(cls, hand_lms: List[Any]) -> bool:
        """Check if all 5 fingers are curled into a closed fist."""
        scale = cls._get_palm_scale(hand_lms)
        for tip_idx, mcp_idx, pip_idx in [
            (INDEX_TIP, INDEX_MCP, INDEX_PIP),
            (MIDDLE_TIP, MIDDLE_MCP, MIDDLE_PIP),
            (RING_TIP, RING_MCP, RING_PIP),
            (PINKY_TIP, PINKY_MCP, PINKY_PIP),
        ]:
            tip = cls._get_xyz(hand_lms[tip_idx])
            pip = cls._get_xyz(hand_lms[pip_idx])
            if tip[1] < pip[1] - 0.02:
                return False

        t_tip = cls._get_xyz(hand_lms[THUMB_TIP])
        p_mcp = cls._get_xyz(hand_lms[PINKY_MCP])
        if cls._dist_2d(t_tip, p_mcp) > scale * 1.5:
            return False

        return True

    @classmethod
    def is_open_palm(cls, hand_lms: List[Any]) -> bool:
        """Check if all 5 fingers are fully extended outward."""
        for tip_idx, pip_idx, mcp_idx in [
            (INDEX_TIP, INDEX_PIP, INDEX_MCP),
            (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
            (RING_TIP, RING_PIP, RING_MCP),
            (PINKY_TIP, PINKY_PIP, PINKY_MCP),
        ]:
            tip = cls._get_xyz(hand_lms[tip_idx])
            pip = cls._get_xyz(hand_lms[pip_idx])
            mcp = cls._get_xyz(hand_lms[mcp_idx])
            if not (tip[1] < pip[1] < mcp[1]):
                return False

        scale = cls._get_palm_scale(hand_lms)
        t_tip = cls._get_xyz(hand_lms[THUMB_TIP])
        p_mcp = cls._get_xyz(hand_lms[PINKY_MCP])
        if cls._dist_2d(t_tip, p_mcp) < scale * 0.9:
            return False

        return True

    @classmethod
    def is_thumbs_up(cls, hand_lms: List[Any]) -> bool:
        """Check if thumb is pointing straight up while other 4 fingers are curled."""
        w = cls._get_xyz(hand_lms[WRIST])
        t_tip = cls._get_xyz(hand_lms[THUMB_TIP])
        t_ip = cls._get_xyz(hand_lms[THUMB_IP])
        t_mcp = cls._get_xyz(hand_lms[THUMB_MCP])

        if not (t_tip[1] < t_ip[1] < t_mcp[1]):
            return False

        scale = cls._get_palm_scale(hand_lms)
        if (w[1] - t_tip[1]) < scale * 0.4:
            return False

        for tip_idx, pip_idx in [
            (INDEX_TIP, INDEX_PIP),
            (MIDDLE_TIP, MIDDLE_PIP),
            (RING_TIP, RING_PIP),
            (PINKY_TIP, PINKY_PIP),
        ]:
            tip = cls._get_xyz(hand_lms[tip_idx])
            pip = cls._get_xyz(hand_lms[pip_idx])
            if tip[1] < pip[1] - 0.01:
                return False

        return True

    @classmethod
    def is_pinching(cls, hand_lms: List[Any]) -> Tuple[bool, Tuple[float, float]]:
        """
        Check if thumb tip and index tip are pinching together.
        Returns: (is_pinching, (midpoint_x, midpoint_y))
        """
        scale = cls._get_palm_scale(hand_lms)
        t_tip = cls._get_xyz(hand_lms[THUMB_TIP])
        i_tip = cls._get_xyz(hand_lms[INDEX_TIP])

        pinch_dist = cls._dist_2d(t_tip, i_tip)
        midpoint = ((t_tip[0] + i_tip[0]) / 2.0, (t_tip[1] + i_tip[1]) / 2.0)
        is_pinch = (pinch_dist / scale) < 0.38
        return is_pinch, midpoint

    def _check_swipe(self, curr_x: float, now: float) -> Optional[str]:
        """
        Evaluate temporal movement buffer for left / right swipe gestures.
        Move hand left -> PREV_IMAGE.
        Move hand right -> NEXT_IMAGE.
        """
        # Append to trajectory buffer
        self._hand_trajectory.append((now, curr_x))

        # Check velocity or return-to-center to release swipe lock
        if self._swipe_lock:
            # Need hand to stop moving or wait until cooldown expires before allowing another swipe
            if len(self._hand_trajectory) >= 4:
                oldest_t, oldest_x = self._hand_trajectory[0]
                dt = max(0.01, now - oldest_t)
                speed = abs(curr_x - oldest_x) / dt
                if speed < 0.25 and (now - self._last_swipe_time) >= self.swipe_cooldown:
                    self._swipe_lock = False
            return None

        # Check if enough historical samples are available (over ~0.12 - 0.45s)
        if len(self._hand_trajectory) < 3:
            return None

        # Look back ~0.20 to 0.35s in trajectory
        start_x = None
        for t, x in self._hand_trajectory:
            if 0.12 <= (now - t) <= 0.40:
                start_x = x
                break

        if start_x is None:
            start_x = self._hand_trajectory[0][1]

        delta_x = curr_x - start_x

        # Check swipe threshold and cooldown
        if abs(delta_x) >= self.swipe_min_distance and (now - self._last_swipe_time) >= self.swipe_cooldown:
            self._last_swipe_time = now
            self._swipe_lock = True
            self._hand_trajectory.clear()

            if delta_x < 0:
                return "PREV_IMAGE"  # Hand moved left
            else:
                return "NEXT_IMAGE"  # Hand moved right

        return None

    def process_hands(
        self,
        multi_hand_landmarks: Optional[List[List[Any]]],
        current_time: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Analyze landmark observations in Image Viewer Mode and return commanded action.

        Returns:
            Dictionary containing:
                - action: 'NONE', 'ZOOM_IN', 'ZOOM_OUT', 'PAN', 'RESET', 'NEXT_IMAGE', 'PREV_IMAGE', 'RANDOM_IMAGE', 'NEUTRAL'
                - zoom_delta: float
                - pan_delta_x: float
                - pan_delta_y: float
                - status: str
                - gesture_name: str
        """
        now = time.time() if current_time is None else current_time

        result = {
            "action": "NONE",
            "zoom_delta": 0.0,
            "pan_delta_x": 0.0,
            "pan_delta_y": 0.0,
            "status": "Ready",
            "gesture_name": "None",
        }

        if not multi_hand_landmarks or len(multi_hand_landmarks) == 0:
            self.reset_tracking()
            result["status"] = "No hands in frame"
            return result

        hand_count = len(multi_hand_landmarks)

        # -------------------------------------------------------------
        # SCENARIO 1: TWO HANDS (Zoom In / Zoom Out)
        # -------------------------------------------------------------
        if hand_count >= 2:
            self._prev_pinch_midpoint = None
            self._open_palm_start_time = 0.0
            self._thumbs_up_start_time = 0.0
            self._hand_trajectory.clear()

            w1 = self._get_xyz(multi_hand_landmarks[0][WRIST])
            w2 = self._get_xyz(multi_hand_landmarks[1][WRIST])
            curr_dist = self._dist_2d(w1, w2)

            if self._prev_two_hand_distance is not None:
                delta_d = curr_dist - self._prev_two_hand_distance
                if abs(delta_d) > 0.012:
                    zoom_factor = delta_d * self.zoom_sensitivity

                    if delta_d > 0:
                        result["action"] = "ZOOM_IN"
                        result["zoom_delta"] = zoom_factor
                        result["gesture_name"] = "Two-Hand Zoom In"
                        result["status"] = f"Zooming In (+{int(zoom_factor * 100)}%)"
                    else:
                        result["action"] = "ZOOM_OUT"
                        result["zoom_delta"] = zoom_factor
                        result["gesture_name"] = "Two-Hand Zoom Out"
                        result["status"] = f"Zooming Out ({int(zoom_factor * 100)}%)"

            self._prev_two_hand_distance = curr_dist
            return result

        # -------------------------------------------------------------
        # SCENARIO 2: SINGLE HAND
        # -------------------------------------------------------------
        self._prev_two_hand_distance = None
        hand_lms = multi_hand_landmarks[0]
        wrist_xyz = self._get_xyz(hand_lms[WRIST])
        palm_center_x = (wrist_xyz[0] + self._get_xyz(hand_lms[MIDDLE_MCP])[0]) / 2.0

        # Check 1: Neutral Fist
        if self.is_fist_neutral(hand_lms):
            self.reset_tracking()
            result["action"] = "NEUTRAL"
            result["gesture_name"] = "Closed Fist (Neutral)"
            result["status"] = "Neutral hand state"
            return result

        # Check 2: Thumbs Up (Random Image)
        if self.is_thumbs_up(hand_lms):
            self._prev_pinch_midpoint = None
            self._open_palm_start_time = 0.0
            self._hand_trajectory.clear()

            if self._thumbs_up_start_time == 0.0:
                self._thumbs_up_start_time = now

            hold_time = now - self._thumbs_up_start_time
            time_since_last_discrete = now - self._last_discrete_action_time

            if hold_time >= 0.25 and time_since_last_discrete >= self.discrete_cooldown:
                self._last_discrete_action_time = now
                self._thumbs_up_start_time = now
                result["action"] = "RANDOM_IMAGE"
                result["gesture_name"] = "Thumbs Up"
                result["status"] = "Loading random image..."
                return result
            else:
                result["gesture_name"] = "Thumbs Up (Holding...)"
                result["status"] = "Thumbs Up detected"
                return result
        else:
            self._thumbs_up_start_time = 0.0

        # Check 3: One-Hand Pinch & Pan (Higher priority than swipe)
        is_pinch, midpoint = self.is_pinching(hand_lms)
        if is_pinch:
            self._hand_trajectory.clear()
            self._open_palm_start_time = 0.0

            if self._prev_pinch_midpoint is not None:
                dx = midpoint[0] - self._prev_pinch_midpoint[0]
                dy = midpoint[1] - self._prev_pinch_midpoint[1]
                movement = math.sqrt(dx * dx + dy * dy)

                if movement > 0.005:
                    pan_x = dx * self.pan_sensitivity
                    pan_y = dy * self.pan_sensitivity
                    result["action"] = "PAN"
                    result["pan_delta_x"] = pan_x
                    result["pan_delta_y"] = pan_y
                    result["gesture_name"] = "Pinch & Pan"
                    result["status"] = f"Panning ({int(pan_x)}, {int(pan_y)})"

            self._prev_pinch_midpoint = midpoint
            return result
        else:
            self._prev_pinch_midpoint = None

        # Check 4: Open Palm (Reset)
        if self.is_open_palm(hand_lms):
            # If hand is moving fast across frame, it's a swipe, not a steady reset!
            if self._open_palm_start_time == 0.0:
                self._open_palm_start_time = now

            hold_time = now - self._open_palm_start_time
            time_since_last_discrete = now - self._last_discrete_action_time

            # Only trigger reset if held steady for at least 0.35s
            if hold_time >= 0.35 and time_since_last_discrete >= self.discrete_cooldown:
                self._last_discrete_action_time = now
                self._open_palm_start_time = now
                self._hand_trajectory.clear()
                result["action"] = "RESET"
                result["gesture_name"] = "Open Palm"
                result["status"] = "Reset view"
                return result

        # Check 5: Horizontal Hand Movement Tracking (Swipe Left / Right)
        swipe_action = self._check_swipe(palm_center_x, now)
        if swipe_action == "PREV_IMAGE":
            result["action"] = "PREV_IMAGE"
            result["gesture_name"] = "Swipe Left (Previous)"
            result["status"] = "Previous image"
            return result
        elif swipe_action == "NEXT_IMAGE":
            result["action"] = "NEXT_IMAGE"
            result["gesture_name"] = "Swipe Right (Next)"
            result["status"] = "Next image"
            return result

        if self.is_open_palm(hand_lms):
            result["gesture_name"] = "Open Palm"
            result["status"] = "Hold open palm steady to reset"
            return result

        result["status"] = "Hand tracked"
        return result
