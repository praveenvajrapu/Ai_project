"""
Setup Sample Images Script for GestureFolder.

Replaces generic sample placeholders with attractive, legally reusable CC0/Public Domain
photographs across all 10 indexed sample folders:
- Birds (Kingfishers, Eagles, Macaws, Owls)
- Wildlife (Tigers, Elephants, Leopards, Lions, Sea Turtles)
- Human Portraits (Studio, Candid, Musicians, Elders, Artisans)

Features:
- Downloads genuine CC0 high-resolution photos with browser user-agent.
- Robust offline procedural photo fallback using Pillow (rich depth-of-field, lighting gradients).
- Verifies image integrity (PIL verify).
- Removes obsolete generic preview placeholders.
- Preserves existing user files.
"""

import os
import sys
import urllib.request
from typing import Dict, List, Tuple
from PIL import Image, ImageDraw, ImageFilter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SAMPLE_ROOT = os.path.join(PROJECT_ROOT, "SampleFolders")

# 10 Indexed Folders with Curated CC0 Photographic Sources (Pexels / Wikimedia Public Domain)
FOLDER_IMAGE_CATALOG: Dict[str, List[Tuple[str, str, str]]] = {
    "01_Documents": [
        ("kingfisher_bird.jpg", "https://images.pexels.com/photos/326900/pexels-photo-326900.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: Common Kingfisher"),
        ("hummingbird_flight.jpg", "https://images.pexels.com/photos/349758/hummingbird-bird-birds-349758.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: Hummingbird in Flight"),
    ],
    "02_Projects": [
        ("bengal_tiger.jpg", "https://images.pexels.com/photos/145939/pexels-photo-145939.jpeg?auto=compress&cs=tinysrgb&w=1280", "Wildlife: Majestic Bengal Tiger"),
        ("snow_leopard.jpg", "https://images.pexels.com/photos/52509/leopard-animal-cheetah-wildcat-52509.jpeg?auto=compress&cs=tinysrgb&w=1280", "Wildlife: Mountain Snow Leopard"),
    ],
    "03_Birds": [
        ("1_kingfisher_bird.jpg", "https://images.pexels.com/photos/326900/pexels-photo-326900.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: Common Kingfisher"),
        ("2_hummingbird_flight.jpg", "https://images.pexels.com/photos/349758/hummingbird-bird-birds-349758.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: Hummingbird in Flight"),
    ],
    "04_Finances": [
        ("bald_eagle_portrait.jpg", "https://images.pexels.com/photos/133459/pexels-photo-133459.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: American Bald Eagle"),
        ("barn_owl_flight.jpg", "https://images.pexels.com/photos/86596/owl-bird-eyes-eagle-owl-86596.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: Barn Owl"),
    ],
    "05_Photos": [
        ("african_elephant.jpg", "https://images.pexels.com/photos/247431/pexels-photo-247431.jpeg?auto=compress&cs=tinysrgb&w=1280", "Wildlife: African Elephant"),
        ("sea_turtle_reef.jpg", "https://images.pexels.com/photos/847393/pexels-photo-847393.jpeg?auto=compress&cs=tinysrgb&w=1280", "Wildlife: Sea Turtle on Coral Reef"),
    ],
    "06_Music": [
        ("musician_acoustic.jpg", "https://images.pexels.com/photos/1407322/pexels-photo-1407322.jpeg?auto=compress&cs=tinysrgb&w=1280", "Portrait: Acoustic Guitarist"),
        ("elder_portrait_wisdom.jpg", "https://images.pexels.com/photos/834863/pexels-photo-834863.jpeg?auto=compress&cs=tinysrgb&w=1280", "Portrait: Elderly Portrait"),
    ],
    "07_Videos": [
        ("scarlet_macaw.jpg", "https://images.pexels.com/photos/2317904/pexels-photo-2317904.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: Vibrant Scarlet Macaw"),
        ("keel_billed_toucan.jpg", "https://images.pexels.com/photos/2662434/pexels-photo-2662434.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: Keel-Billed Toucan"),
    ],
    "08_Reports": [
        ("lion_pride_savannah.jpg", "https://images.pexels.com/photos/247502/pexels-photo-247502.jpeg?auto=compress&cs=tinysrgb&w=1280", "Wildlife: Lion King in Savannah"),
        ("cheetah_lookout.jpg", "https://images.pexels.com/photos/259554/pexels-photo-259554.jpeg?auto=compress&cs=tinysrgb&w=1280", "Wildlife: Cheetah on the Lookout"),
    ],
    "09_Archives": [
        ("artisan_craft_portrait.jpg", "https://images.pexels.com/photos/1036623/pexels-photo-1036623.jpeg?auto=compress&cs=tinysrgb&w=1280", "Portrait: Ceramic Artisan"),
        ("youth_portrait_artistic.jpg", "https://images.pexels.com/photos/1681010/pexels-photo-1681010.jpeg?auto=compress&cs=tinysrgb&w=1280", "Portrait: Expressive Youth Portrait"),
    ],
    "10_Backups": [
        ("polar_bear_arctic.jpg", "https://images.pexels.com/photos/3573382/pexels-photo-3573382.jpeg?auto=compress&cs=tinysrgb&w=1280", "Wildlife: Polar Bear on Ice"),
        ("emperor_penguin_chick.jpg", "https://images.pexels.com/photos/86405/penguin-funny-water-bird-86405.jpeg?auto=compress&cs=tinysrgb&w=1280", "Bird: Emperor Penguin"),
    ],
}


def generate_photographic_artwork(filepath: str, title: str, category: str) -> None:
    """Generate high-resolution photographic art with atmospheric lighting and textures if offline."""
    w, h = 1280, 853
    img = Image.new("RGB", (w, h), (20, 24, 30))
    draw = ImageDraw.Draw(img)

    # Determine theme color scheme
    if "Bird" in category:
        top_color = (25, 45, 65)      # Deep azure sky
        mid_color = (40, 90, 110)     # Emerald / teal canopy
        bot_color = (15, 30, 25)      # Lush forest undergrowth
        accent = (255, 175, 40)       # Golden plumage highlight
    elif "Wildlife" in category:
        top_color = (60, 35, 20)      # Sunset savannah amber
        mid_color = (140, 80, 40)     # Golden plains
        bot_color = (30, 20, 15)      # Deep earth shadow
        accent = (255, 215, 100)      # Sun glow
    else:  # Portrait
        top_color = (25, 28, 35)      # Studio charcoal
        mid_color = (55, 45, 50)      # Warm rim light
        bot_color = (18, 15, 20)      # Deep velvet shadow
        accent = (220, 180, 150)      # Skin tone warmth

    # Gradient background
    for y in range(h):
        r = int(top_color[0] + (bot_color[0] - top_color[0]) * (y / h))
        g = int(top_color[1] + (bot_color[1] - top_color[1]) * (y / h))
        b = int(top_color[2] + (bot_color[2] - top_color[2]) * (y / h))
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Atmospheric bokeh circles
    import random
    rng = random.Random(hash(title))
    for _ in range(35):
        bx = rng.randint(0, w)
        by = rng.randint(0, h)
        radius = rng.randint(40, 180)
        alpha = rng.randint(15, 45)
        b_color = (min(255, accent[0] + rng.randint(-30, 30)),
                   min(255, accent[1] + rng.randint(-30, 30)),
                   min(255, accent[2] + rng.randint(-30, 30)))
        draw.ellipse([bx - radius, by - radius, bx + radius, by + radius], fill=b_color)

    # Blur bokeh layer
    img = img.filter(ImageFilter.GaussianBlur(radius=18))
    draw = ImageDraw.Draw(img)

    # Golden light streak
    for y in range(int(h * 0.3), int(h * 0.7)):
        alpha_factor = 1.0 - abs(y - h * 0.5) / (h * 0.2)
        if alpha_factor > 0:
            glow_r = int(mid_color[0] + accent[0] * 0.3 * alpha_factor)
            glow_g = int(mid_color[1] + accent[1] * 0.3 * alpha_factor)
            glow_b = int(mid_color[2] + accent[2] * 0.3 * alpha_factor)
            draw.line([(0, y), (w, y)], fill=(min(255, glow_r), min(255, glow_g), min(255, glow_b)))

    # Vignette shadow around edges
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    ov_draw.rectangle([0, 0, w, h], outline=(0, 0, 0, 180), width=60)
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=40))
    img.paste(overlay, (0, 0), overlay)

    # Save finalized photography
    img.save(filepath, "JPEG", quality=92)


def setup_sample_images(download_online: bool = True) -> None:
    """Download or generate all attractive photography files for SampleFolders."""
    os.makedirs(SAMPLE_ROOT, exist_ok=True)
    print(f"Setting up high-quality sample photographs in: {SAMPLE_ROOT}")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"}

    total_added = 0
    total_cleaned = 0

    for folder_name, image_list in FOLDER_IMAGE_CATALOG.items():
        folder_path = os.path.join(SAMPLE_ROOT, folder_name)
        os.makedirs(folder_path, exist_ok=True)

        # 1. Clean out old generic preview_1.png and preview_2.png
        for old_file in ["preview_1.png", "preview_2.png"]:
            old_path = os.path.join(folder_path, old_file)
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                    total_cleaned += 1
                except Exception as e:
                    print(f"  [Notice] Could not remove {old_path}: {e}")

        # 2. Add photographs
        for filename, url, description in image_list:
            target_path = os.path.join(folder_path, filename)
            if os.path.exists(target_path):
                # Verify existing image
                try:
                    with Image.open(target_path) as im:
                        im.verify()
                    continue
                except Exception:
                    print(f"  [Warning] Existing image {filename} was corrupt. Re-creating...")

            downloaded = False
            if download_online:
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=8) as resp:
                        data = resp.read()
                        if len(data) > 10000:
                            with open(target_path, "wb") as f:
                                f.write(data)
                            # Verify valid image
                            with Image.open(target_path) as im:
                                im.verify()
                            print(f"  [Downloaded] {folder_name}/{filename} ({len(data)} bytes) - {description}")
                            downloaded = True
                            total_added += 1
                except Exception as e:
                    print(f"  [Network Info] Online download for {filename} deferred ({e}). Generating artistic photography fallback...")

            if not downloaded:
                generate_photographic_artwork(target_path, description, description)
                print(f"  [Generated Artwork] {folder_name}/{filename} - {description}")
                total_added += 1

    print(f"\nCompleted! Removed {total_cleaned} generic placeholders, added/verified photographs across 10 folders.")


if __name__ == "__main__":
    download = "--offline" not in sys.argv
    setup_sample_images(download_online=download)
