"""
download_sample_image.py
-------------------------
Optional helper script: downloads one free sample image so you can test the
detector immediately, without needing to supply your own photo first.

Usage:
    python src/download_sample_image.py

This is completely optional. You can always just drop your own .jpg/.png
files into the images/ folder instead.
"""

from pathlib import Path
import urllib.request
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "images" / "sample_images"

# A well-known public test image used in the official Ultralytics docs/examples.
SAMPLE_IMAGE_URL = "https://ultralytics.com/images/bus.jpg"
SAMPLE_IMAGE_NAME = "bus.jpg"


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    destination = SAMPLE_DIR / SAMPLE_IMAGE_NAME

    if destination.exists():
        print(f"[INFO] Sample image already exists at: {destination}")
        return

    print(f"[INFO] Downloading sample image from {SAMPLE_IMAGE_URL} ...")
    try:
        urllib.request.urlretrieve(SAMPLE_IMAGE_URL, destination)
    except Exception as exc:
        sys.exit(
            f"[ERROR] Could not download sample image: {exc}\n"
            f"        Check your internet connection, or simply place your own "
            f"image inside the images/ folder instead."
        )

    print(f"[DONE] Sample image saved to: {destination}")
    print("[NEXT] Run: python src/detect.py")


if __name__ == "__main__":
    main()
