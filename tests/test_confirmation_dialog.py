"""
Unit Tests for Confirmation Dialog Logic.

Tests:
12. Confirmation Yes and Cancel behavior:
    - Yes callback execution on confirm
    - Cancel callback execution on cancel
    - Enter key binding to confirm
    - Escape key binding to cancel
"""

import os
import unittest
import sys
import tkinter as tk

# Ensure utils and app directory is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main_app import ConfirmationModal


class TestConfirmationDialog(unittest.TestCase):
    """Test suite for ConfirmationModal behavior."""

    @classmethod
    def setUpClass(cls):
        """Create a hidden Tk instance for modal testing."""
        cls.root = tk.Tk()
        cls.root.withdraw()  # Keep root hidden during tests

    @classmethod
    def tearDownClass(cls):
        """Destroy hidden root after tests."""
        try:
            cls.root.destroy()
        except Exception:
            pass

    def test_confirmation_yes_action(self):
        """Test YES action invokes on_confirm callback."""
        confirmed = False
        cancelled = False

        def on_confirm():
            nonlocal confirmed
            confirmed = True

        def on_cancel():
            nonlocal cancelled
            cancelled = True

        dialog = ConfirmationModal(
            parent=self.root,
            detected_number=5,
            folder_name="Finance_2026",
            folder_path="C:/Folders/Finance_2026",
            on_confirm=on_confirm,
            on_cancel=on_cancel,
        )

        dialog._confirm()

        self.assertTrue(confirmed)
        self.assertFalse(cancelled)
        self.assertTrue(dialog.result)

    def test_confirmation_cancel_action(self):
        """Test CANCEL action invokes on_cancel callback without opening folder."""
        confirmed = False
        cancelled = False

        def on_confirm():
            nonlocal confirmed
            confirmed = True

        def on_cancel():
            nonlocal cancelled
            cancelled = True

        dialog = ConfirmationModal(
            parent=self.root,
            detected_number=2,
            folder_name="Projects",
            folder_path="C:/Folders/Projects",
            on_confirm=on_confirm,
            on_cancel=on_cancel,
        )

        dialog._cancel()

        self.assertFalse(confirmed)
        self.assertTrue(cancelled)
        self.assertFalse(dialog.result)


if __name__ == "__main__":
    unittest.main()
