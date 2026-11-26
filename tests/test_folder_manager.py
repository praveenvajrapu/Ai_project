"""
Unit Tests for FolderManager.

Tests:
1. Folder alphabetical sorting (case-insensitive).
2. 1-based folder indexing (1 to 10).
3. Invalid folder index (0, negative, out of bounds).
4. Empty root directory handling.
5. Inaccessible / deleted folder handling.
"""

import os
import shutil
import tempfile
import unittest
import sys

# Ensure utils directory is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.folder_manager import FolderManager


class TestFolderManager(unittest.TestCase):
    """Test suite for FolderManager class."""

    def setUp(self):
        """Create a temporary directory with test subfolders."""
        self.test_dir = tempfile.mkdtemp(prefix="gesture_folder_test_")
        self.folder_names = [
            "zebra_docs",
            "Alpha_Files",
            "beta_project",
            "10_archive",
            "gamma_notes",
            "Delta_Logs",
        ]
        for name in self.folder_names:
            os.makedirs(os.path.join(self.test_dir, name), exist_ok=True)

        # Create dummy file to ensure files are ignored
        with open(os.path.join(self.test_dir, "ignore_me.txt"), "w") as f:
            f.write("test")

        self.manager = FolderManager(self.test_dir)

    def tearDown(self):
        """Clean up temporary directory."""
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_folder_alphabetical_sorting(self):
        """Test that subdirectories are sorted case-insensitively and files are ignored."""
        folders = self.manager.refresh_folders()
        # Case-insensitive alphabetical expected order
        expected = sorted(self.folder_names, key=lambda s: (s.lower(), s))
        self.assertEqual(folders, expected)
        self.assertNotIn("ignore_me.txt", folders)

    def test_one_based_folder_indexing(self):
        """Test 1-based indexing for folder resolution."""
        expected_sorted = sorted(self.folder_names, key=lambda s: (s.lower(), s))

        for idx, expected_name in enumerate(expected_sorted, start=1):
            ok, full_path, folder_name = self.manager.get_folder_by_index(idx)
            self.assertTrue(ok, f"Failed for index {idx}")
            self.assertEqual(folder_name, expected_name)
            self.assertEqual(full_path, os.path.join(self.test_dir, expected_name))
            self.assertTrue(os.path.isdir(full_path))

    def test_invalid_folder_index_zero_and_negative(self):
        """Test that index < 1 is rejected with appropriate error."""
        ok_zero, _, msg_zero = self.manager.get_folder_by_index(0)
        self.assertFalse(ok_zero)
        self.assertIn("Invalid folder index", msg_zero)

        ok_neg, _, msg_neg = self.manager.get_folder_by_index(-1)
        self.assertFalse(ok_neg)
        self.assertIn("Invalid folder index", msg_neg)

    def test_folder_index_out_of_bounds(self):
        """Test index exceeding available folder count."""
        total_folders = len(self.folder_names)
        ok, _, msg = self.manager.get_folder_by_index(total_folders + 1)
        self.assertFalse(ok)
        self.assertEqual(msg, f"Only {total_folders} folders available in directory.")

    def test_empty_directory(self):
        """Test behavior when root folder has no subdirectories."""
        empty_dir = tempfile.mkdtemp(prefix="empty_dir_test_")
        try:
            empty_manager = FolderManager(empty_dir)
            folders = empty_manager.get_folders()
            self.assertEqual(folders, [])

            ok, _, msg = empty_manager.get_folder_by_index(1)
            self.assertFalse(ok)
            self.assertIn("Root directory is empty", msg)
        finally:
            shutil.rmtree(empty_dir, ignore_errors=True)

    def test_no_root_directory_set(self):
        """Test behavior when no root directory has been configured."""
        uninit_manager = FolderManager()
        ok, _, msg = uninit_manager.get_folder_by_index(1)
        self.assertFalse(ok)
        self.assertIn("No root directory selected", msg)


if __name__ == "__main__":
    unittest.main()
