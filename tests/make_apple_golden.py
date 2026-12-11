"""Record what the app gives for a fixed set of apple photos.

Run once on the code BEFORE a change:  python -I tests/make_apple_golden.py
tests/test_apple_unchanged.py then checks the code still gives exactly that.
"""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from module.classification import predict_ripeness  # noqa: E402
from module.Module1.live_camera import ApplePredictionProcessor  # noqa: E402
from UI.image_pipeline import crop_apple, decode_image, detect_apples  # noqa: E402

DATASET = ROOT / "Apple Ripeness Levels Image Dataset"
GOLDEN = Path(__file__).with_name("apple_golden.json")
PER_CLASS = 4
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def golden_photos() -> list[Path]:
    """The first PER_CLASS photos (sorted by name) of every apple class."""
    return [
        photo
        for class_dir in sorted(p for p in DATASET.iterdir() if p.is_dir())
        for photo in sorted(
            p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )[:PER_CLASS]
    ]


def snapshot(photo: Path) -> dict:
    """Boxes, detection message, predictions and live-camera boxes for one photo."""
    data = photo.read_bytes()
    # GrabCut is randomised, so seed it before every detect and predict.
    cv2.setRNGSeed(0)
    preprocessing, _, detections, _, message = detect_apples(decode_image(data))
    predictions = []
    for detection in detections:
        crop = crop_apple(preprocessing, detection["bbox"])
        cv2.setRNGSeed(0)
        outcome = predict_ripeness(crop)
        predictions.append(
            [outcome["label"], round(outcome["confidence"], 6), bool(outcome["is_apple"])]
        )
    live_boxes = ApplePredictionProcessor()._detect_apple_boxes(decode_image(data))
    return {
        "photo": photo.relative_to(ROOT).as_posix(),
        "message": message,
        "boxes": [[int(v) for v in d["bbox"]] for d in detections],
        "predictions": predictions,
        "live_boxes": [[int(v) for v in box] for box in live_boxes],
    }


if __name__ == "__main__":
    records = [snapshot(photo) for photo in golden_photos()]
    GOLDEN.write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} photos to {GOLDEN}")
