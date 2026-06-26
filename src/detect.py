"""
detect.py
---------
Object Detection on images using a pre-trained YOLOv8 model (Ultralytics).

What this script does:
    1. Loads a pre-trained YOLOv8 model (trained on the COCO dataset, 80 object
       classes such as person, car, dog, laptop, etc.).
    2. Runs detection on every image inside the `images/` folder
       (or a single image path passed with --source).
    3. Draws bounding boxes + class labels + confidence scores on each image.
    4. Saves the annotated images into `outputs/`.
    5. Prints a clean summary in the terminal of what was detected.

Usage (from the project root, with the virtual environment activated):
    python src/detect.py
    python src/detect.py --source images/sample_images/dog.jpg
    python src/detect.py --model yolov8s.pt --conf 0.4

Author: (your name here)
"""

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Project paths (these stay correct no matter where you run the script from,
# as long as the folder structure below is not renamed)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "images"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Read command-line options. Every option has a sensible default,
    so the script works with zero arguments: `python src/detect.py`."""
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 object detection on one image or a folder of images."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(DEFAULT_INPUT_DIR),
        help="Path to a single image OR a folder of images. "
        "Default: the project's images/ folder.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Which pre-trained YOLOv8 model to use. Options (smallest -> largest, "
        "faster -> more accurate): yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, "
        "yolov8x.pt. Default: yolov8n.pt (nano - fastest, good for laptops/CPU).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (0-1). Detections below this score are discarded. "
        "Default: 0.25.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Folder where annotated images will be saved. Default: outputs/.",
    )
    return parser.parse_args()


def collect_image_paths(source: Path) -> list[Path]:
    """Return a list of image file paths from `source`.

    `source` can be:
        - a single image file
        - a folder containing image files (searched one level deep, including
          the sample_images/ subfolder)
    """
    if source.is_file():
        if source.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            sys.exit(f"[ERROR] '{source}' is not a supported image type.")
        return [source]

    if source.is_dir():
        images = sorted(
            p
            for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
        )
        if not images:
            sys.exit(
                f"[ERROR] No images found in '{source}'.\n"
                f"        Add some .jpg / .png files to the images/ folder "
                f"(or images/sample_images/) and try again."
            )
        return images

    sys.exit(f"[ERROR] '{source}' does not exist. Check the path and try again.")


def main() -> None:
    args = parse_args()

    source_path = Path(args.source)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = collect_image_paths(source_path)
    print(f"[INFO] Found {len(image_paths)} image(s) to process.")

    # ---------------------------------------------------------------------
    # Load the pre-trained model.
    # Ultralytics automatically downloads the weights file (e.g. yolov8n.pt)
    # the first time it's used, and caches it locally for next time.
    # ---------------------------------------------------------------------
    print(f"[INFO] Loading model '{args.model}' (downloads automatically on first run)...")
    model = YOLO(args.model)

    total_detections = 0

    for img_path in image_paths:
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            save=False,   # we save manually below so we control the filename/location
            verbose=False,
        )

        result = results[0]
        num_objects = len(result.boxes)
        total_detections += num_objects

        # Save the annotated image (bounding boxes + labels drawn on it)
        save_path = output_dir / f"{img_path.stem}_detected.jpg"
        result.save(filename=str(save_path))

        # Print a readable summary for this image
        print(f"\n[RESULT] {img_path.name}: {num_objects} object(s) detected")
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            print(f"    - {class_name:<15} confidence: {confidence:.2%}")

        print(f"    Saved annotated image -> {save_path}")

    print(f"\n[DONE] Processed {len(image_paths)} image(s), "
          f"{total_detections} total object(s) detected.")
    print(f"[DONE] All annotated images are saved in: {output_dir}")


if __name__ == "__main__":
    main()
