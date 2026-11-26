"""
Centralized Application Mode & State Manager.

Maintains strict separation between FOLDER_SELECTION (ML finger counting)
and IMAGE_VIEWER (Landmark-based image control), preventing cross-mode gesture
interference and enforcing neutral-state transitions between modes.
"""

from enum import Enum
from typing import Optional, Callable, List


class AppMode(str, Enum):
    """Supported application operational modes."""
    FOLDER_SELECTION = "FOLDER_SELECTION"
    CONFIRMATION = "CONFIRMATION"
    IMAGE_VIEWER = "IMAGE_VIEWER"
    CAMERA_PAUSED = "CAMERA_PAUSED"
    EXIT = "EXIT"


class ModeManager:
    """
    Central state manager orchestrating active gesture controllers,
    mode transitions, command gating, and neutral-state release enforcement.
    """

    def __init__(self, initial_mode: AppMode = AppMode.FOLDER_SELECTION):
        self._current_mode = initial_mode
        self._previous_mode: Optional[AppMode] = None
        self._requires_neutral_release = False
        self._listeners: List[Callable[[AppMode, Optional[AppMode]], None]] = []

    @property
    def current_mode(self) -> AppMode:
        """Return the active application mode."""
        return self._current_mode

    @property
    def previous_mode(self) -> Optional[AppMode]:
        """Return the previous application mode."""
        return self._previous_mode

    @property
    def requires_neutral_release(self) -> bool:
        """Whether a neutral hand pose or hand removal is required before accepting new commands."""
        return self._requires_neutral_release

    def add_mode_listener(self, listener: Callable[[AppMode, Optional[AppMode]], None]) -> None:
        """Register a callback for mode transition events."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def set_mode(self, new_mode: AppMode, require_neutral: bool = True) -> bool:
        """
        Transition to a new application mode.

        Args:
            new_mode: Target AppMode to switch to.
            require_neutral: Whether to mandate neutral hand state before next command.

        Returns:
            True if transition succeeded.
        """
        if self._current_mode == new_mode:
            return False

        self._previous_mode = self._current_mode
        self._current_mode = new_mode

        # Enforce neutral release barrier across mode changes
        if require_neutral:
            self._requires_neutral_release = True

        # Notify registered listeners
        for listener in self._listeners:
            try:
                listener(self._current_mode, self._previous_mode)
            except Exception as e:
                print(f"[ModeManager] Listener error on {new_mode}: {e}")

        return True

    def notify_neutral_observed(self) -> None:
        """Called when a neutral fist (class 0) or hand removal is observed."""
        self._requires_neutral_release = False

    def check_and_update_neutral(self, is_neutral_gesture: bool, hands_present: bool) -> bool:
        """
        Verify if the neutral release condition has been satisfied.

        Args:
            is_neutral_gesture: True if closed fist / 0 fingers is observed.
            hands_present: True if at least one hand is detected in frame.

        Returns:
            True if neutral state requirement is satisfied (or not required),
            False if still awaiting neutral gesture or hand removal.
        """
        if not self._requires_neutral_release:
            return True

        # Either no hands in view or an explicit neutral fist clears the barrier
        if not hands_present or is_neutral_gesture:
            self._requires_neutral_release = False
            return True

        return False

    def can_execute_folder_command(self) -> bool:
        """
        Validate whether folder selection commands are permitted.
        Permitted ONLY when in FOLDER_SELECTION mode and not awaiting neutral release.
        """
        if self._current_mode != AppMode.FOLDER_SELECTION:
            return False
        if self._requires_neutral_release:
            return False
        return True

    def can_execute_image_command(self) -> bool:
        """
        Validate whether image control commands are permitted.
        Permitted ONLY when in IMAGE_VIEWER mode and not awaiting neutral release.
        """
        if self._current_mode != AppMode.IMAGE_VIEWER:
            return False
        if self._requires_neutral_release:
            return False
        return True

    def can_execute_confirmation(self) -> bool:
        """Validate whether confirmation dialog commands are active."""
        return self._current_mode == AppMode.CONFIRMATION

    def is_camera_active(self) -> bool:
        """Return whether camera processing should continue."""
        return self._current_mode not in (AppMode.CAMERA_PAUSED, AppMode.EXIT)

    def reset_neutral_requirement(self) -> None:
        """Manually clear the neutral release barrier."""
        self._requires_neutral_release = False

    def require_neutral(self) -> None:
        """Manually mandate a neutral release barrier."""
        self._requires_neutral_release = True
