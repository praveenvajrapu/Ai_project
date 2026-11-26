"""
Operating System Folder Launcher.

Handles opening folders across Windows, macOS, and Linux using native OS commands.
"""

import os
import sys
import subprocess
from typing import Tuple


def open_folder(folder_path: str) -> Tuple[bool, str]:
    """
    Open the specified folder path in the native file explorer.

    Supported platforms:
    - Windows: os.startfile()
    - macOS: subprocess.Popen(['open', path])
    - Linux: subprocess.Popen(['xdg-open', path])

    Args:
        folder_path: Absolute or relative path to the folder.

    Returns:
        Tuple of (success: bool, message: str)
    """
    if not folder_path:
        return False, "Folder path cannot be empty."

    resolved_path = os.path.abspath(folder_path)

    if not os.path.exists(resolved_path):
        return False, f"Folder does not exist: {resolved_path}"

    if not os.path.isdir(resolved_path):
        return False, f"Path is not a directory: {resolved_path}"

    try:
        platform = sys.platform

        if platform.startswith("win"):
            # Windows: native startfile
            os.startfile(resolved_path)
            return True, f"Opened folder: {resolved_path}"

        elif platform == "darwin":
            # macOS: open command
            subprocess.Popen(["open", resolved_path])
            return True, f"Opened folder: {resolved_path}"

        elif platform.startswith("linux"):
            # Linux: xdg-open
            subprocess.Popen(["xdg-open", resolved_path])
            return True, f"Opened folder: {resolved_path}"

        else:
            return False, f"Unsupported operating system: {platform}"

    except PermissionError as pe:
        return False, f"Permission denied opening folder: {pe}"
    except FileNotFoundError as fnf:
        return False, f"System launcher utility not found: {fnf}"
    except Exception as ex:
        return False, f"Error launching folder: {str(ex)}"
