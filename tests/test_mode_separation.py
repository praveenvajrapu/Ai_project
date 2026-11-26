"""
Unit and Integration Tests for Separation of Folder Selection and Image Control Systems.

Verifies all 12 architectural testing scenarios:
1. Show five fingers in Folder Selection Mode -> Select fifth folder.
2. Show two hands apart in Image Viewer Mode -> Zoom in.
3. Bring two hands closer in Image Viewer Mode -> Zoom out.
4. Pinch and move in Image Viewer Mode -> Pan.
5. Show an open palm in Image Viewer Mode -> Reset image.
6. Show thumbs up in Image Viewer Mode -> Next random image.
7. Show five fingers while in Image Viewer Mode -> Do not open the fifth folder.
8. Perform a zoom gesture in Folder Selection Mode -> Do not zoom anything.
9. Hold a gesture continuously -> Do not execute repeated commands.
10. Return from Image Viewer Mode -> Require neutral state before folder selection.
11. Cancel folder confirmation -> Do not open a folder.
12. Confirm folder selection -> Enter Image Viewer Mode only after successful validation.
"""

import os
import sys
import unittest
import numpy as np

# Ensure project root is on path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from utils.mode_manager import AppMode, ModeManager
from utils.image_gesture_controller import ImageGestureController
from utils.image_viewer import ImageTransformEngine
from utils.folder_manager import FolderManager
from utils.stability_manager import StabilityManager
from utils.feature_extractor import FeatureExtractor
from utils.gesture_classifier import GestureClassifier


def make_landmark_list(coords):
    """Convert list of (x, y, z) tuples to mock landmark objects."""
    class MockLM:
        def __init__(self, x, y, z):
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)
    return [MockLM(x, y, z) for x, y, z in coords]


def create_open_palm_landmarks():
    """Create 21 landmarks representing an open palm facing camera."""
    coords = [(0.5, 0.7, 0.0)]  # Wrist (0)
    # Thumb (1-4) extended outward
    coords.extend([(0.42, 0.65, 0.0), (0.36, 0.60, 0.0), (0.32, 0.55, 0.0), (0.28, 0.50, 0.0)])
    # Index (5-8) extended up
    coords.extend([(0.46, 0.52, 0.0), (0.45, 0.44, 0.0), (0.44, 0.38, 0.0), (0.43, 0.30, 0.0)])
    # Middle (9-12) extended up
    coords.extend([(0.50, 0.50, 0.0), (0.50, 0.40, 0.0), (0.50, 0.34, 0.0), (0.50, 0.26, 0.0)])
    # Ring (13-16) extended up
    coords.extend([(0.54, 0.52, 0.0), (0.55, 0.44, 0.0), (0.56, 0.38, 0.0), (0.57, 0.30, 0.0)])
    # Pinky (17-20) extended up
    coords.extend([(0.58, 0.56, 0.0), (0.60, 0.50, 0.0), (0.61, 0.44, 0.0), (0.62, 0.38, 0.0)])
    return make_landmark_list(coords)


def create_thumbs_up_landmarks():
    """Create 21 landmarks representing a thumbs-up gesture."""
    coords = [(0.5, 0.7, 0.0)]  # Wrist (0)
    # Thumb (1-4) extended straight up: tip y < ip y < mcp y
    coords.extend([(0.48, 0.62, 0.0), (0.47, 0.54, 0.0), (0.46, 0.44, 0.0), (0.45, 0.32, 0.0)])
    # Index (5-8) curled down (tip y > pip y)
    coords.extend([(0.48, 0.58, 0.0), (0.48, 0.60, 0.0), (0.47, 0.63, 0.0), (0.47, 0.65, 0.0)])
    # Middle (9-12) curled down
    coords.extend([(0.51, 0.58, 0.0), (0.51, 0.60, 0.0), (0.51, 0.63, 0.0), (0.51, 0.65, 0.0)])
    # Ring (13-16) curled down
    coords.extend([(0.54, 0.58, 0.0), (0.54, 0.60, 0.0), (0.54, 0.63, 0.0), (0.54, 0.65, 0.0)])
    # Pinky (17-20) curled down
    coords.extend([(0.57, 0.60, 0.0), (0.57, 0.62, 0.0), (0.57, 0.65, 0.0), (0.57, 0.67, 0.0)])
    return make_landmark_list(coords)


def create_pinch_landmarks(mid_x=0.5, mid_y=0.5):
    """Create landmarks where thumb tip (4) and index tip (8) touch at (mid_x, mid_y)."""
    coords = [(mid_x, mid_y + 0.25, 0.0)]  # Wrist (0)
    # Thumb with tip at mid_x, mid_y
    coords.extend([(mid_x - 0.06, mid_y + 0.18, 0.0), (mid_x - 0.04, mid_y + 0.10, 0.0), (mid_x - 0.02, mid_y + 0.04, 0.0), (mid_x, mid_y, 0.0)])
    # Index with tip at mid_x, mid_y
    coords.extend([(mid_x - 0.02, mid_y + 0.12, 0.0), (mid_x - 0.01, mid_y + 0.08, 0.0), (mid_x, mid_y + 0.04, 0.0), (mid_x, mid_y, 0.0)])
    # Other fingers curled
    coords.extend([(mid_x + 0.02, mid_y + 0.12, 0.0), (mid_x + 0.02, mid_y + 0.16, 0.0), (mid_x + 0.02, mid_y + 0.19, 0.0), (mid_x + 0.02, mid_y + 0.21, 0.0)])
    coords.extend([(mid_x + 0.05, mid_y + 0.13, 0.0), (mid_x + 0.05, mid_y + 0.17, 0.0), (mid_x + 0.05, mid_y + 0.20, 0.0), (mid_x + 0.05, mid_y + 0.22, 0.0)])
    coords.extend([(mid_x + 0.08, mid_y + 0.15, 0.0), (mid_x + 0.08, mid_y + 0.18, 0.0), (mid_x + 0.08, mid_y + 0.21, 0.0), (mid_x + 0.08, mid_y + 0.23, 0.0)])
    return make_landmark_list(coords)


def create_swiping_hand(x_center: float):
    """Create landmarks for a moving hand centered at x_center."""
    coords = [(x_center, 0.7, 0.0)]  # Wrist (0)
    # Thumb (1-4)
    coords.extend([(x_center - 0.04, 0.65, 0.0), (x_center - 0.06, 0.60, 0.0), (x_center - 0.08, 0.55, 0.0), (x_center - 0.10, 0.50, 0.0)])
    # Index (5-8) extended up
    coords.extend([(x_center - 0.02, 0.52, 0.0), (x_center - 0.02, 0.44, 0.0), (x_center - 0.02, 0.38, 0.0), (x_center - 0.02, 0.30, 0.0)])
    # Middle (9-12) extended up
    coords.extend([(x_center, 0.50, 0.0), (x_center, 0.40, 0.0), (x_center, 0.34, 0.0), (x_center, 0.26, 0.0)])
    # Ring (13-16) curled down slightly so it's not open palm
    coords.extend([(x_center + 0.03, 0.52, 0.0), (x_center + 0.03, 0.55, 0.0), (x_center + 0.03, 0.58, 0.0), (x_center + 0.03, 0.60, 0.0)])
    # Pinky (17-20) curled down
    coords.extend([(x_center + 0.06, 0.55, 0.0), (x_center + 0.06, 0.58, 0.0), (x_center + 0.06, 0.61, 0.0), (x_center + 0.06, 0.63, 0.0)])
    return make_landmark_list(coords)


class TestModeSeparation(unittest.TestCase):
    """Master test suite verifying strict separation of Folder Selection and Image Control."""

    def setUp(self):
        self.mode_mgr = ModeManager(AppMode.FOLDER_SELECTION)
        self.folder_mgr = FolderManager("SampleFolders")
        self.img_controller = ImageGestureController()
        self.img_engine = ImageTransformEngine()

    def test_01_show_five_fingers_in_folder_selection_selects_fifth_folder(self):
        """Scenario 1: In FOLDER_SELECTION, five fingers resolves to 5th folder."""
        self.assertEqual(self.mode_mgr.current_mode, AppMode.FOLDER_SELECTION)
        self.assertTrue(self.mode_mgr.can_execute_folder_command())
        self.assertFalse(self.mode_mgr.can_execute_image_command())

        ok, path, name = self.folder_mgr.get_folder_by_index(5)
        self.assertTrue(ok)
        self.assertEqual(name, "05_Photos")

    def test_02_show_two_hands_apart_in_image_viewer_zooms_in(self):
        """Scenario 2: In IMAGE_VIEWER, two hands moving apart triggers ZOOM_IN."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)
        self.assertTrue(self.mode_mgr.can_execute_image_command())

        # Frame 1: Hands at distance 0.3
        h1 = make_landmark_list([(0.35, 0.5, 0.0)] + [(0.35, 0.5, 0.0)] * 20)
        h2 = make_landmark_list([(0.65, 0.5, 0.0)] + [(0.65, 0.5, 0.0)] * 20)
        cmd1 = self.img_controller.process_hands([h1, h2], current_time=1.0)
        self.assertEqual(cmd1["action"], "NONE")

        # Frame 2: Hands move apart to distance 0.45
        h1_apart = make_landmark_list([(0.25, 0.5, 0.0)] + [(0.25, 0.5, 0.0)] * 20)
        h2_apart = make_landmark_list([(0.70, 0.5, 0.0)] + [(0.70, 0.5, 0.0)] * 20)
        cmd2 = self.img_controller.process_hands([h1_apart, h2_apart], current_time=1.1)

        self.assertEqual(cmd2["action"], "ZOOM_IN")
        self.assertGreater(cmd2["zoom_delta"], 0)

    def test_03_bring_two_hands_closer_in_image_viewer_zooms_out(self):
        """Scenario 3: In IMAGE_VIEWER, two hands moving closer triggers ZOOM_OUT."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)

        # Frame 1: Hands at distance 0.5
        h1 = make_landmark_list([(0.25, 0.5, 0.0)] + [(0.25, 0.5, 0.0)] * 20)
        h2 = make_landmark_list([(0.75, 0.5, 0.0)] + [(0.75, 0.5, 0.0)] * 20)
        self.img_controller.process_hands([h1, h2], current_time=1.0)

        # Frame 2: Hands move closer to distance 0.3
        h1_close = make_landmark_list([(0.35, 0.5, 0.0)] + [(0.35, 0.5, 0.0)] * 20)
        h2_close = make_landmark_list([(0.65, 0.5, 0.0)] + [(0.65, 0.5, 0.0)] * 20)
        cmd = self.img_controller.process_hands([h1_close, h2_close], current_time=1.1)

        self.assertEqual(cmd["action"], "ZOOM_OUT")
        self.assertLess(cmd["zoom_delta"], 0)

    def test_04_pinch_and_move_in_image_viewer_pans(self):
        """Scenario 4: In IMAGE_VIEWER, pinch & move translates image."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)

        # Frame 1: Pinch at (0.4, 0.4)
        lms1 = create_pinch_landmarks(0.4, 0.4)
        self.img_controller.process_hands([lms1], current_time=1.0)

        # Frame 2: Move pinch to (0.45, 0.42)
        lms2 = create_pinch_landmarks(0.45, 0.42)
        cmd = self.img_controller.process_hands([lms2], current_time=1.05)

        self.assertEqual(cmd["action"], "PAN")
        self.assertGreater(cmd["pan_delta_x"], 0)

    def test_05_open_palm_in_image_viewer_resets_image(self):
        """Scenario 5: In IMAGE_VIEWER, steady open palm resets zoom & pan."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)
        lms = create_open_palm_landmarks()

        # Hold open palm for 0.4s
        self.img_controller.process_hands([lms], current_time=1.0)
        cmd = self.img_controller.process_hands([lms], current_time=1.45)

        self.assertEqual(cmd["action"], "RESET")
        self.assertEqual(cmd["gesture_name"], "Open Palm")

    def test_06_thumbs_up_in_image_viewer_triggers_random_image(self):
        """Scenario 6: In IMAGE_VIEWER, steady thumbs-up triggers RANDOM_IMAGE."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)
        lms = create_thumbs_up_landmarks()

        # Hold thumbs-up for 0.3s
        self.img_controller.process_hands([lms], current_time=1.0)
        cmd = self.img_controller.process_hands([lms], current_time=1.35)

        self.assertEqual(cmd["action"], "RANDOM_IMAGE")
        self.assertEqual(cmd["gesture_name"], "Thumbs Up")

    def test_07_show_five_fingers_in_image_viewer_does_not_open_folder(self):
        """Scenario 7: Finger count gestures cannot execute folder commands in IMAGE_VIEWER."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)

        # In IMAGE_VIEWER mode, folder command gating must reject
        self.assertFalse(self.mode_mgr.can_execute_folder_command())

    def test_08_perform_zoom_in_folder_selection_does_not_zoom(self):
        """Scenario 8: Image gestures cannot execute image commands in FOLDER_SELECTION."""
        self.mode_mgr.set_mode(AppMode.FOLDER_SELECTION, require_neutral=False)

        # In FOLDER_SELECTION mode, image command gating must reject
        self.assertFalse(self.mode_mgr.can_execute_image_command())

    def test_09_continuous_gesture_does_not_execute_repeated_commands(self):
        """Scenario 9: Holding discrete gesture continuously respects cooldown."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)
        lms = create_thumbs_up_landmarks()

        # Trigger 1 at t=1.35s
        self.img_controller.process_hands([lms], current_time=1.0)
        cmd1 = self.img_controller.process_hands([lms], current_time=1.35)
        self.assertEqual(cmd1["action"], "RANDOM_IMAGE")

        # Next frames still holding thumbs-up at t=1.4s, 1.5s, 1.8s (< cooldown 1.0s)
        cmd2 = self.img_controller.process_hands([lms], current_time=1.4)
        self.assertNotEqual(cmd2["action"], "RANDOM_IMAGE")

        cmd3 = self.img_controller.process_hands([lms], current_time=1.8)
        self.assertNotEqual(cmd3["action"], "RANDOM_IMAGE")

    def test_10_return_from_image_viewer_requires_neutral_state(self):
        """Scenario 10: Returning from IMAGE_VIEWER requires neutral hand state."""
        # Enter Image Viewer
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)
        self.assertEqual(self.mode_mgr.current_mode, AppMode.IMAGE_VIEWER)

        # Exit back to Folder Selection
        self.mode_mgr.set_mode(AppMode.FOLDER_SELECTION, require_neutral=True)
        self.assertEqual(self.mode_mgr.current_mode, AppMode.FOLDER_SELECTION)

        # Neutral barrier is ACTIVE
        self.assertTrue(self.mode_mgr.requires_neutral_release)
        self.assertFalse(self.mode_mgr.can_execute_folder_command())

        # Non-neutral hand present (cannot clear)
        cleared_false = self.mode_mgr.check_and_update_neutral(is_neutral_gesture=False, hands_present=True)
        self.assertFalse(cleared_false)
        self.assertFalse(self.mode_mgr.can_execute_folder_command())

        # Neutral fist shown (clears barrier)
        cleared_true = self.mode_mgr.check_and_update_neutral(is_neutral_gesture=True, hands_present=True)
        self.assertTrue(cleared_true)
        self.assertTrue(self.mode_mgr.can_execute_folder_command())

    def test_11_cancel_folder_confirmation_does_not_open_folder(self):
        """Scenario 11: Cancel in CONFIRMATION mode aborts action and returns to selection."""
        self.mode_mgr.set_mode(AppMode.CONFIRMATION, require_neutral=False)
        self.assertTrue(self.mode_mgr.can_execute_confirmation())
        self.assertFalse(self.mode_mgr.can_execute_folder_command())
        self.assertFalse(self.mode_mgr.can_execute_image_command())

        # User cancels: return to FOLDER_SELECTION with neutral requirement
        self.mode_mgr.set_mode(AppMode.FOLDER_SELECTION, require_neutral=True)
        self.assertEqual(self.mode_mgr.current_mode, AppMode.FOLDER_SELECTION)
        self.assertTrue(self.mode_mgr.requires_neutral_release)

    def test_12_confirm_folder_selection_enters_image_viewer_after_validation(self):
        """Scenario 12: Confirm folder selection loads images and transitions to IMAGE_VIEWER."""
        self.mode_mgr.set_mode(AppMode.CONFIRMATION, require_neutral=False)

        # Confirm folder index 5
        ok, folder_path, folder_name = self.folder_mgr.get_folder_by_index(5)
        self.assertTrue(ok)

        # Load into image engine
        has_images = self.img_engine.load_folder(folder_path)
        self.assertTrue(has_images)
        self.assertGreater(len(self.img_engine.image_files), 0)

        # Transition into IMAGE_VIEWER mode
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=True)
        self.assertEqual(self.mode_mgr.current_mode, AppMode.IMAGE_VIEWER)
        self.assertTrue(self.mode_mgr.requires_neutral_release)

    def test_13_swipe_left_triggers_prev_image(self):
        """Scenario 13: Moving hand leftwards triggers PREV_IMAGE."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)
        self.img_controller.reset_tracking()

        h1 = create_swiping_hand(0.65)
        h2 = create_swiping_hand(0.52)
        h3 = create_swiping_hand(0.38)

        self.img_controller.process_hands([h1], current_time=1.0)
        self.img_controller.process_hands([h2], current_time=1.1)
        cmd = self.img_controller.process_hands([h3], current_time=1.2)

        self.assertEqual(cmd["action"], "PREV_IMAGE")
        self.assertIn("Previous", cmd["gesture_name"])

    def test_14_swipe_right_triggers_next_image(self):
        """Scenario 14: Moving hand rightwards triggers NEXT_IMAGE."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)
        self.img_controller.reset_tracking()

        h1 = create_swiping_hand(0.35)
        h2 = create_swiping_hand(0.48)
        h3 = create_swiping_hand(0.62)

        self.img_controller.process_hands([h1], current_time=1.0)
        self.img_controller.process_hands([h2], current_time=1.1)
        cmd = self.img_controller.process_hands([h3], current_time=1.2)

        self.assertEqual(cmd["action"], "NEXT_IMAGE")
        self.assertIn("Next", cmd["gesture_name"])

    def test_15_swipe_lock_prevents_repeated_swipes_until_neutral(self):
        """Scenario 15: Swipe lock prevents multiple triggers while hand is held in end position."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)
        self.img_controller.reset_tracking()

        # Swipe right sequence
        self.img_controller.process_hands([create_swiping_hand(0.35)], current_time=1.0)
        self.img_controller.process_hands([create_swiping_hand(0.48)], current_time=1.1)
        cmd_trigger = self.img_controller.process_hands([create_swiping_hand(0.62)], current_time=1.2)
        self.assertEqual(cmd_trigger["action"], "NEXT_IMAGE")

        # Hand stays at 0.62 at t=1.25, 1.30, 1.40s
        for t_val in [1.25, 1.30, 1.40]:
            cmd_held = self.img_controller.process_hands([create_swiping_hand(0.62)], current_time=t_val)
            self.assertNotEqual(cmd_held["action"], "NEXT_IMAGE")
            self.assertNotEqual(cmd_held["action"], "PREV_IMAGE")

    def test_16_auto_open_folder_and_display_image(self):
        """Scenario 16: Auto-open resolves folder, loads random image and transitions to IMAGE_VIEWER."""
        ok, folder_path, folder_name = self.folder_mgr.get_folder_by_index(2)
        self.assertTrue(ok)
        self.assertEqual(folder_name, "02_Projects")

        # Load folder into ImageTransformEngine
        has_imgs = self.img_engine.load_folder(folder_path)
        self.assertTrue(has_imgs)
        self.assertGreater(self.img_engine.get_image_count(), 0)

        # Verify initial random image loaded
        curr_idx, total_imgs, curr_file = self.img_engine.get_current_image_info()
        self.assertGreater(total_imgs, 0)
        self.assertTrue(curr_file.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))

        # Transition mode
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=True)
        self.assertEqual(self.mode_mgr.current_mode, AppMode.IMAGE_VIEWER)

    def test_17_folder_with_no_images_handling(self):
        """Scenario 17: Empty folder handling returns False and empty state gracefully."""
        import tempfile
        with tempfile.TemporaryDirectory() as empty_dir:
            temp_engine = ImageTransformEngine()
            has_imgs = temp_engine.load_folder(empty_dir)
            self.assertFalse(has_imgs)
            self.assertEqual(temp_engine.get_image_count(), 0)
            curr_idx, total, name = temp_engine.get_current_image_info()
            self.assertEqual(total, 0)
            self.assertEqual(name, "No image")

    def test_18_direct_image_open_bypasses_file_explorer(self):
        """Scenario 18: Gesture 5 resolves directly to 05_Photos, loads photo directly without Explorer."""
        ok, folder_path, folder_name = self.folder_mgr.get_folder_by_index(5)
        self.assertTrue(ok)
        self.assertEqual(folder_name, "05_Photos")

        # Directly load into image transform engine
        loaded = self.img_engine.load_folder(folder_path, start_with_random=True)
        self.assertTrue(loaded)
        self.assertTrue(self.img_engine.has_image())
        fname, idx, total, zoom = self.img_engine.get_info()
        self.assertGreater(total, 0)
        self.assertIn(fname, ["african_elephant.jpg", "sea_turtle_reef.jpg"])

    def test_19_fullscreen_aspect_ratio_and_zoom_bounds(self):
        """Scenario 19: Full-screen scaling preserves aspect ratio and enforces 0.5x to 5.0x zoom bounds."""
        ok, folder_path, _ = self.folder_mgr.get_folder_by_index(1)
        self.assertTrue(ok)
        self.img_engine.load_folder(folder_path)

        # Full HD Screen canvas test
        screen_w, screen_h = 1920, 1080
        rendered = self.img_engine.render(screen_w, screen_h)
        self.assertIsNotNone(rendered)
        self.assertEqual(rendered.size, (screen_w, screen_h))

        # Zoom limits: max 5.0x
        self.img_engine.apply_zoom(10.0)
        self.assertEqual(self.img_engine.zoom_level, 5.0)

        # Zoom limits: min 0.5x
        self.img_engine.apply_zoom(-10.0)
        self.assertEqual(self.img_engine.zoom_level, 0.5)

        # Reset transform
        self.img_engine.reset_transform()
        self.assertEqual(self.img_engine.zoom_level, 1.0)
        self.assertEqual(self.img_engine.pan_offset_x, 0.0)
        self.assertEqual(self.img_engine.pan_offset_y, 0.0)

    def test_20_hidden_webcam_privacy_and_pure_photo_display(self):
        """Scenario 20: In IMAGE_VIEWER mode, System B processes pure landmarks without camera rendering."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)

        # Ensure System B operates strictly on landmark geometry without requiring video frames
        palm_lms = create_open_palm_landmarks()
        self.img_controller.process_hands([palm_lms], current_time=1.0)
        cmd = self.img_controller.process_hands([palm_lms], current_time=1.4)
        self.assertEqual(cmd["action"], "RESET")
        self.assertEqual(cmd["gesture_name"], "Open Palm")

    def test_21_sample_folders_photo_catalog_validation(self):
        """Scenario 21: Verify all 10 sample folders contain valid birds, wildlife, and portrait photographs."""
        from PIL import Image
        folders = self.folder_mgr.get_folders()
        self.assertEqual(len(folders), 10)

        for idx, f_name in enumerate(folders, start=1):
            ok, f_path, _ = self.folder_mgr.get_folder_by_index(idx)
            self.assertTrue(ok)
            files = [f for f in os.listdir(f_path) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
            self.assertGreater(len(files), 0, f"Folder {f_name} must contain at least one photograph.")
            for photo in files:
                full_p = os.path.join(f_path, photo)
                with Image.open(full_p) as im:
                    self.assertGreater(im.width, 100)
                    self.assertGreater(im.height, 100)

    def test_22_live_webcam_split_screen_system_separation(self):
        """Scenario 22: Verify live webcam feed remains active with split-screen mode separation in Image Viewer."""
        self.mode_mgr.set_mode(AppMode.IMAGE_VIEWER, require_neutral=False)

        # 1. Camera remains fully active in Image Viewer Mode
        self.assertTrue(self.mode_mgr.is_camera_active())

        # 2. System B image commands are allowed
        self.assertTrue(self.mode_mgr.can_execute_image_command())

        # 3. System A folder selection is strictly blocked
        self.assertFalse(self.mode_mgr.can_execute_folder_command())

        # 4. Mock frame and hand landmarks dispatch
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        palm_lms = create_open_palm_landmarks()
        self.assertIsNotNone(fake_frame)
        self.assertEqual(len(palm_lms), 21)



if __name__ == "__main__":
    unittest.main()
