"""
Seed Dataset Generator for GestureFolder.

Generates anatomically consistent hand pose landmark samples across classes 0 to 10
incorporating natural biomechanical joint geometry, rotation angles, finger curling variations,
and session grouping. Used to initialize gesture_data.csv and train the baseline model.
"""

import os
import sys
import math
import random
import numpy as np

# Ensure utils directory is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.feature_extractor import FeatureExtractor, get_feature_names, TOTAL_FEATURES


def rotate_point(x: float, y: float, z: float, yaw: float, pitch: float, roll: float):
    """Apply 3D Euler rotation."""
    # Yaw (Z)
    x1 = x * math.cos(yaw) - y * math.sin(yaw)
    y1 = x * math.sin(yaw) + y * math.cos(yaw)
    z1 = z

    # Pitch (X)
    y2 = y1 * math.cos(pitch) - z1 * math.sin(pitch)
    z2 = y1 * math.sin(pitch) + z1 * math.cos(pitch)
    x2 = x1

    # Roll (Y)
    x3 = x2 * math.cos(roll) + z2 * math.sin(roll)
    z3 = -x2 * math.sin(roll) + z2 * math.cos(roll)
    y3 = y2

    return x3, y3, z3


def generate_hand_landmarks(is_left: bool, extended_fingers: list, noise_level: float = 0.02):
    """
    Generate 21 landmarks for a single hand with specified finger extension state.
    extended_fingers: list of 5 booleans [thumb, index, middle, ring, pinky].
    """
    # Hand base coordinates
    sign = -1.0 if is_left else 1.0

    wrist = (0.0, 0.0, 0.0)

    # Base MCP positions
    mcp_positions = {
        0: (sign * 0.15, -0.25, 0.0),  # Thumb CMC
        1: (sign * 0.10, -0.55, 0.0),  # Index MCP
        2: (sign * 0.00, -0.65, 0.0),  # Middle MCP
        3: (sign * -0.10, -0.58, 0.0), # Ring MCP
        4: (sign * -0.20, -0.50, 0.0), # Pinky MCP
    }

    # Extended directions (unit vectors pointing upward/outward)
    finger_dirs = {
        0: (sign * 0.5, -0.86, 0.0),
        1: (sign * 0.1, -0.99, 0.0),
        2: (sign * 0.0, -1.00, 0.0),
        3: (sign * -0.1, -0.99, 0.0),
        4: (sign * -0.25, -0.96, 0.0),
    }

    landmarks = [wrist]

    # Finger 0: Thumb (1: CMC, 2: MCP, 3: IP, 4: TIP)
    cmc = mcp_positions[0]
    landmarks.append(cmc)
    t_ext = extended_fingers[0]
    tdx, tdy, tdz = finger_dirs[0]
    if t_ext:
        mcp = (cmc[0] + tdx * 0.15, cmc[1] + tdy * 0.15, cmc[2] + tdz * 0.15)
        ip = (mcp[0] + tdx * 0.15, mcp[1] + tdy * 0.15, mcp[2] + tdz * 0.15)
        tip = (ip[0] + tdx * 0.15, ip[1] + tdy * 0.15, ip[2] + tdz * 0.15)
    else:
        # Curled thumb against palm
        mcp = (cmc[0] + sign * 0.08, cmc[1] - 0.05, cmc[2] + 0.08)
        ip = (mcp[0] + sign * 0.05, mcp[1] + 0.10, mcp[2] + 0.05)
        tip = (ip[0] - sign * 0.02, ip[1] + 0.08, ip[2] + 0.02)
    landmarks.extend([mcp, ip, tip])

    # Fingers 1 to 4: Index, Middle, Ring, Pinky
    # Each has MCP, PIP, DIP, TIP
    for f_idx in range(1, 5):
        mcp = mcp_positions[f_idx]
        landmarks.append(mcp)
        ext = extended_fingers[f_idx]
        fdx, fdy, fdz = finger_dirs[f_idx]

        if ext:
            pip = (mcp[0] + fdx * 0.22, mcp[1] + fdy * 0.22, mcp[2] + fdz * 0.22)
            dip = (pip[0] + fdx * 0.18, pip[1] + fdy * 0.18, pip[2] + fdz * 0.18)
            tip = (dip[0] + fdx * 0.15, dip[1] + fdy * 0.15, dip[2] + fdz * 0.15)
        else:
            # Curled finger into fist
            pip = (mcp[0] + fdx * 0.12, mcp[1] + fdy * 0.12, mcp[2] + 0.15)
            dip = (pip[0], pip[1] + 0.20, pip[2] + 0.10)
            tip = (dip[0], dip[1] + 0.18, dip[2] - 0.05)
        landmarks.extend([pip, dip, tip])

    # Apply random 3D rotation and noise
    yaw = random.uniform(-0.35, 0.35)
    pitch = random.uniform(-0.35, 0.35)
    roll = random.uniform(-0.25, 0.25)
    scale_var = random.uniform(0.85, 1.20)
    tx = random.uniform(0.3, 0.7)
    ty = random.uniform(0.4, 0.7)
    tz = random.uniform(-0.1, 0.1)

    final_lms = []
    for x, y, z in landmarks:
        rx, ry, rz = rotate_point(x * scale_var, y * scale_var, z * scale_var, yaw, pitch, roll)
        nx = rx + random.gauss(0, noise_level) + tx
        ny = ry + random.gauss(0, noise_level) + ty
        nz = rz + random.gauss(0, noise_level) + tz
        final_lms.append({"x": nx, "y": ny, "z": nz})

    return final_lms


def generate_seed_data(output_csv: str, samples_per_class: int = 150):
    """Generate seed dataset with multiple sessions and balanced classes 0-10."""
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    headers = ["session_id", "label"] + get_feature_names()

    rows = []
    num_sessions = 6

    # Finger extensions configurations for finger counts 0 to 5
    finger_combos = {
        0: [[False, False, False, False, False]],
        1: [
            [False, True, False, False, False],  # Index only
            [True, False, False, False, False],  # Thumb only
        ],
        2: [
            [False, True, True, False, False],   # Index + Middle (Peace/V)
            [True, True, False, False, False],   # Thumb + Index (Gun)
        ],
        3: [
            [False, True, True, True, False],    # Index + Middle + Ring
            [True, True, True, False, False],    # Thumb + Index + Middle
        ],
        4: [
            [False, True, True, True, True],     # 4 fingers without thumb
            [True, True, True, True, False],     # Thumb + 3 fingers
        ],
        5: [
            [True, True, True, True, True],      # Full open hand (5 fingers)
        ],
    }

    for label in range(11):
        for s_idx in range(samples_per_class):
            sess_id = f"session_{1 + (s_idx % num_sessions)}"

            if label <= 5:
                # Can be single hand (Right or Left), or 2 hands (e.g. 1 hand showing gesture + 1 fist)
                is_two_handed = (random.random() < 0.25)
                hand_choice = "Right" if random.random() < 0.65 else "Left"
                combos = finger_combos[label]
                chosen_combo = random.choice(combos)

                if not is_two_handed:
                    lms = generate_hand_landmarks(is_left=(hand_choice == "Left"), extended_fingers=chosen_combo)
                    handedness = [{"label": hand_choice}]
                    features, _ = FeatureExtractor.extract_features([lms], handedness)
                else:
                    # Primary hand + fist
                    lms_main = generate_hand_landmarks(is_left=False, extended_fingers=chosen_combo)
                    lms_fist = generate_hand_landmarks(is_left=True, extended_fingers=[False, False, False, False, False])
                    handedness = [{"label": "Right"}, {"label": "Left"}]
                    features, _ = FeatureExtractor.extract_features([lms_main, lms_fist], handedness)

            else:
                # Classes 6 to 10 require two hands
                # Partition label into (count_left, count_right)
                # e.g., 6 -> 5+1 or 3+3 or 4+2
                possible_splits = []
                for c1 in range(1, 6):
                    c2 = label - c1
                    if 0 <= c2 <= 5:
                        possible_splits.append((c1, c2))

                c_left, c_right = random.choice(possible_splits)
                combo_l = random.choice(finger_combos[c_left])
                combo_r = random.choice(finger_combos[c_right])

                lms_l = generate_hand_landmarks(is_left=True, extended_fingers=combo_l)
                lms_r = generate_hand_landmarks(is_left=False, extended_fingers=combo_r)
                handedness = [{"label": "Left"}, {"label": "Right"}]
                features, _ = FeatureExtractor.extract_features([lms_l, lms_r], handedness)

            if features is not None:
                row_str = f"{sess_id},{label}," + ",".join([f"{v:.6f}" for v in features])
                rows.append(row_str)

    with open(output_csv, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for r in rows:
            f.write(r + "\n")

    print(f"[Seed Generator] Successfully generated {len(rows)} samples across classes 0-10.")
    print(f"[Seed Generator] Saved to: {output_csv}")


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "gesture_data.csv")
    generate_seed_data(out_path, samples_per_class=120)
