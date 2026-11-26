"""
Image Transformation and Rendering Engine for GestureFolder.

Manages folder image assets, applies real-time zoom scaling (0.5x to 5.0x),
pan translation, image navigation (next/previous/random), and rendering.
"""

import os
import random
from typing import List, Optional, Tuple
from PIL import Image, ImageOps


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"}


class ImageTransformEngine:
    """
    Maintains active image state, calculates zoom/pan matrices,
    and renders output frames for the desktop UI preserving aspect ratio.
    """

    def __init__(self):
        self.current_folder: str = ""
        self.image_files: List[str] = []
        self.current_image_index: int = 0
        self.original_image: Optional[Image.Image] = None
        self.current_filename: str = ""

        # Transform parameters
        self.zoom_level: float = 1.0
        self.pan_offset_x: float = 0.0
        self.pan_offset_y: float = 0.0

        # Constraints
        self.min_zoom: float = 0.5
        self.max_zoom: float = 5.0

    def load_folder(self, folder_path: str, start_with_random: bool = True) -> bool:
        """
        Scan directory for supported image files and load an image.

        Args:
            folder_path: Absolute or relative directory path.
            start_with_random: Whether to pick a random image initially.

        Returns:
            True if at least one image was found and loaded.
        """
        self.current_folder = os.path.abspath(folder_path) if folder_path else ""
        self.image_files = []
        self.original_image = None
        self.current_filename = ""
        self.reset_transform()

        if not self.current_folder or not os.path.isdir(self.current_folder):
            return False

        try:
            for entry in os.listdir(self.current_folder):
                ext = os.path.splitext(entry)[1].lower()
                if ext in SUPPORTED_IMAGE_EXTS:
                    full_p = os.path.join(self.current_folder, entry)
                    if os.path.isfile(full_p):
                        self.image_files.append(entry)

            self.image_files.sort(key=lambda s: s.lower())

            if self.image_files:
                if start_with_random and len(self.image_files) > 1:
                    self.current_image_index = random.randint(0, len(self.image_files) - 1)
                else:
                    self.current_image_index = 0
                return self._load_current_image()
            return False

        except Exception as e:
            print(f"[ImageTransformEngine] Error scanning folder: {e}")
            return False

    def _load_current_image(self) -> bool:
        """Load image from disk corresponding to current index."""
        if not self.image_files or not (0 <= self.current_image_index < len(self.image_files)):
            return False

        fname = self.image_files[self.current_image_index]
        full_path = os.path.join(self.current_folder, fname)

        try:
            img = Image.open(full_path)
            self.original_image = ImageOps.exif_transpose(img).convert("RGB")
            self.current_filename = fname
            self.reset_transform()
            return True
        except Exception as e:
            print(f"[ImageTransformEngine] Failed opening {full_path}: {e}")
            self.original_image = None
            return False

    def next_image(self) -> bool:
        """
        Navigate to the next image in alphabetical order.

        Returns:
            True if image was loaded.
        """
        if not self.image_files:
            return False
        self.current_image_index = (self.current_image_index + 1) % len(self.image_files)
        return self._load_current_image()

    def prev_image(self) -> bool:
        """
        Navigate to the previous image in alphabetical order.

        Returns:
            True if image was loaded.
        """
        if not self.image_files:
            return False
        self.current_image_index = (self.current_image_index - 1) % len(self.image_files)
        return self._load_current_image()

    def next_random_image(self) -> bool:
        """
        Load a different random image from the folder.

        Returns:
            True if a new image was loaded.
        """
        if not self.image_files:
            return False

        if len(self.image_files) == 1:
            return self._load_current_image()

        choices = [i for i in range(len(self.image_files)) if i != self.current_image_index]
        self.current_image_index = random.choice(choices)
        return self._load_current_image()

    def apply_zoom(self, delta_zoom: float) -> None:
        """Adjust zoom level by delta within [0.5, 5.0]."""
        self.zoom_level = max(self.min_zoom, min(self.max_zoom, round(self.zoom_level + delta_zoom, 2)))

    def apply_pan(self, delta_x: float, delta_y: float) -> None:
        """Adjust pan offsets by delta pixels."""
        self.pan_offset_x += delta_x
        self.pan_offset_y += delta_y

    def reset_transform(self) -> None:
        """Reset zoom to 1.0 and pan to center (0, 0)."""
        self.zoom_level = 1.0
        self.pan_offset_x = 0.0
        self.pan_offset_y = 0.0

    def has_image(self) -> bool:
        """Check if an image is currently loaded in memory."""
        return self.original_image is not None and len(self.image_files) > 0

    def get_image_count(self) -> int:
        """Return total number of supported image files in currently loaded folder."""
        return len(self.image_files)

    def get_current_image_info(self) -> Tuple[int, int, str]:
        """Return (current_index_1based, total_images, current_filename)."""
        total = len(self.image_files)
        idx = self.current_image_index + 1 if total > 0 else 0
        name = self.current_filename if self.current_filename else "No image"
        return idx, total, name

    def get_info(self) -> Tuple[str, int, int, float]:
        """Return (filename, current_index_1based, total_images, zoom_percentage)."""
        total = len(self.image_files)
        idx = self.current_image_index + 1 if total > 0 else 0
        return self.current_filename, idx, total, self.zoom_level

    def render(self, target_width: int, target_height: int) -> Optional[Image.Image]:
        """
        Scale, translate, and composite original image to fit target canvas size
        while strictly preserving original aspect ratio.

        Args:
            target_width: Canvas width in pixels.
            target_height: Canvas height in pixels.

        Returns:
            PIL Image sized (target_width, target_height) or None if no image loaded.
        """
        if self.original_image is None or target_width <= 10 or target_height <= 10:
            return None

        orig_w, orig_h = self.original_image.size

        # Base scale to fit comfortably without distortion
        base_scale = min(target_width / orig_w, target_height / orig_h) * 0.94
        effective_scale = max(0.05, base_scale * self.zoom_level)

        new_w = max(10, int(orig_w * effective_scale))
        new_h = max(10, int(orig_h * effective_scale))

        resized = self.original_image.resize((new_w, new_h), Image.Resampling.BILINEAR)

        # Center + pan offset
        center_x = (target_width - new_w) // 2 + int(self.pan_offset_x)
        center_y = (target_height - new_h) // 2 + int(self.pan_offset_y)

        canvas = Image.new("RGB", (target_width, target_height), (16, 18, 22))
        canvas.paste(resized, (center_x, center_y))

        return canvas
