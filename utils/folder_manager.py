"""
Folder Indexing and Directory Manager.

Dynamically scans, filters, and sorts folders in a root directory using
case-insensitive alphabetical order and 1-based indexing.
"""

import os
from typing import List, Tuple, Optional


class FolderManager:
    """
    Manages scanning and resolving folders in a user-selected root directory.
    Folders are sorted alphabetically (case-insensitive) and indexed 1-based.
    """

    def __init__(self, root_dir: str = ""):
        self.root_dir = ""
        self.cached_folders: List[str] = []
        if root_dir:
            self.set_root_directory(root_dir)

    def set_root_directory(self, root_dir: str) -> Tuple[bool, str]:
        """
        Set or update the root directory.

        Args:
            root_dir: Target root directory path.

        Returns:
            Tuple of (success: bool, message: str)
        """
        if not root_dir:
            self.root_dir = ""
            self.cached_folders = []
            return False, "Root folder path is empty."

        clean_path = os.path.abspath(root_dir.strip())
        if not os.path.exists(clean_path):
            return False, f"Directory does not exist: {clean_path}"

        if not os.path.isdir(clean_path):
            return False, f"Path is not a directory: {clean_path}"

        self.root_dir = clean_path
        folders = self.refresh_folders()
        return True, f"Root folder set. Found {len(folders)} subfolder(s)."

    def get_root_directory(self) -> str:
        """Return the current root directory path."""
        return self.root_dir

    def refresh_folders(self) -> List[str]:
        """
        Dynamically scan the root directory and return sorted subdirectories.
        Ignores files and handles inaccessible items gracefully.

        Returns:
            List of folder names sorted alphabetically (case-insensitive).
        """
        if not self.root_dir or not os.path.isdir(self.root_dir):
            self.cached_folders = []
            return []

        try:
            entries = os.listdir(self.root_dir)
            folders = []
            for entry in entries:
                full_path = os.path.join(self.root_dir, entry)
                try:
                    if os.path.isdir(full_path):
                        folders.append(entry)
                except (PermissionError, OSError):
                    continue

            # Alphabetical case-insensitive sorting
            folders.sort(key=lambda name: (name.lower(), name))
            self.cached_folders = folders
            return folders
        except Exception:
            self.cached_folders = []
            return []

    def get_folders(self) -> List[str]:
        """Return the cached folder list, refreshing from disk."""
        return self.refresh_folders()

    def get_folder_count(self) -> int:
        """Return the total number of subdirectories in the root folder."""
        return len(self.refresh_folders())

    def get_folder_by_index(self, index: int) -> Tuple[bool, str, str]:
        """
        Resolve a 1-based folder index to its corresponding directory.

        Mapping:
        1 -> First folder alphabetically
        2 -> Second folder alphabetically
        ...
        10 -> Tenth folder alphabetically

        Args:
            index: 1-based folder index (1 to 10).

        Returns:
            Tuple of (success: bool, full_path: str, message_or_name: str)
        """
        if not self.root_dir:
            return False, "", "No root directory selected. Please select a folder first."

        if not os.path.isdir(self.root_dir):
            return False, "", f"Root directory no longer exists: {self.root_dir}"

        folders = self.refresh_folders()
        count = len(folders)

        if count == 0:
            return False, "", f"Root directory is empty (0 folders found): {self.root_dir}"

        if index < 1:
            return False, "", f"Invalid folder index {index}. Index must be >= 1."

        if index > count:
            return False, "", f"Only {count} folders available in directory."

        folder_name = folders[index - 1]
        full_path = os.path.join(self.root_dir, folder_name)

        if not os.path.isdir(full_path):
            # The folder might have been deleted or renamed
            self.refresh_folders()
            return False, "", f"Folder '{folder_name}' is no longer accessible."

        return True, full_path, folder_name
