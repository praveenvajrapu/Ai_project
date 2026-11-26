"""
Resource Path Resolution Helper for Development and PyInstaller Packaging.

Resolves file paths whether running directly from Python source or as a
bundled single-file PyInstaller Windows Executable (_MEIPASS).
"""

import os
import sys


def get_resource_path(relative_path: str) -> str:
    """
    Get absolute path to resource, compatible with PyInstaller bundles and source code.

    Args:
        relative_path: Relative file path (e.g. 'gesture_model.pkl', 'icon.ico').

    Returns:
        Absolute path to the resolved file.
    """
    # Check PyInstaller bundle directory first
    if hasattr(sys, "_MEIPASS"):
        bundle_path = os.path.join(sys._MEIPASS, relative_path)
        if os.path.exists(bundle_path):
            return bundle_path

    # Check relative to current working directory
    cwd_path = os.path.abspath(relative_path)
    if os.path.exists(cwd_path):
        return cwd_path

    # Check relative to this module's directory
    module_dir = os.path.abspath(os.path.dirname(__file__))
    parent_dir = os.path.abspath(os.path.join(module_dir, ".."))

    candidate1 = os.path.join(parent_dir, relative_path)
    if os.path.exists(candidate1):
        return candidate1

    candidate2 = os.path.join(parent_dir, "models", os.path.basename(relative_path))
    if os.path.exists(candidate2):
        return candidate2

    candidate3 = os.path.join(parent_dir, "assets", os.path.basename(relative_path))
    if os.path.exists(candidate3):
        return candidate3

    # Default to cwd path
    return cwd_path
