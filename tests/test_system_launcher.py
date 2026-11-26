"""
Unit Tests for SystemLauncher OS Folder Utility.

Tests:
13. Folder launcher error handling:
    - Empty path handling
    - Non-existent path handling
    - File path instead of directory handling
    - Valid directory handling
"""

import os
import tempfile
import unittest
import sys
from unittest.mock import patch

# Ensure utils directory is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.system_launcher import open_folder


class TestSystemLauncher(unittest.TestCase):
    """Test suite for system_launcher."""

    def test_empty_folder_path(self):
        """Test launching with empty folder path fails cleanly."""
        success, msg = open_folder("")
        self.assertFalse(success)
        self.assertIn("cannot be empty", msg)

    def test_nonexistent_folder_path(self):
        """Test launching non-existent directory path fails cleanly."""
        fake_path = os.path.abspath("non_existent_folder_xyz_12345")
        success, msg = open_folder(fake_path)
        self.assertFalse(success)
        self.assertIn("does not exist", msg)

    def test_file_instead_of_directory(self):
        """Test launching a file instead of a folder fails cleanly."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_file_path = f.name

        try:
            success, msg = open_folder(temp_file_path)
            self.assertFalse(success)
            self.assertIn("not a directory", msg)
        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)

    @patch("os.startfile", create=True)
    def test_valid_directory_windows(self, mock_startfile):
        """Test launching valid directory on Windows."""
        temp_dir = tempfile.mkdtemp()
        try:
            with patch("sys.platform", "win32"):
                success, msg = open_folder(temp_dir)
                self.assertTrue(success)
                self.assertIn("Opened folder", msg)
                mock_startfile.assert_called_once_with(os.path.abspath(temp_dir))
        finally:
            if os.path.exists(temp_dir):
                os.rmdir(temp_dir)


if __name__ == "__main__":
    unittest.main()
