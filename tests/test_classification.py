"""Classification with the picked fruit's model."""
import dataclasses
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402

import module.fruits  # noqa: E402
from module.classification import predict_ripeness  # noqa: E402
from module.fruits import BANANA  # noqa: E402
from UI.image_pipeline import analyse_image, crop_apple, decode_image, detect_apples  # noqa: E402

BANANA_DATASET = ROOT / "Banana Ripeness Dataset"


def first_photo(stage: str) -> Path:
    return sorted((BANANA_DATASET / stage).glob("*.jpg"))[0]


def sample_photos(per_stage: int) -> list[Path]:
    """Photos spread through each stage folder, so every variety appears."""
    photos = []
    for stage in BANANA.stages:
        files = sorted((BANANA_DATASET / stage).glob("*.jpg"))
        photos += files[::len(files) // per_stage][:per_stage]
    return photos


def turned(photo: Path, angle: float) -> bytes:
    """The photo on a square of its own background colour, turned by ``angle`` degrees."""
    image = cv2.imread(str(photo))
    height, width = image.shape[:2]
    side = int(np.ceil(np.hypot(height, width))) + 2
    edges = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    background = tuple(int(v) for v in np.median(edges, axis=0))
    square = np.full((side, side, 3), background, np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top:top + height, left:left + width] = image
    matrix = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
    square = cv2.warpAffine(square, matrix, (side, side), borderValue=background)
    return cv2.imencode(".png", square)[1].tobytes()


def largest_banana(data: bytes):
    """The largest banana reported in a photo, or None when none is reported."""
    cv2.setRNGSeed(0)
    bananas = analyse_image(data, fruit="banana").apples
    return max(bananas, key=lambda result: result.bbox[2] * result.bbox[3], default=None)


def elongation(crop: np.ndarray) -> float:
    return max(crop.shape[:2]) / min(crop.shape[:2])


@unittest.skipUnless(BANANA_DATASET.is_dir(), "banana dataset not downloaded")
class ClassificationTest(unittest.TestCase):
    def test_missing_banana_model_reports_error(self):
        missing = dataclasses.replace(BANANA, model_path=Path("missing.pkl"))
        with mock.patch.dict(module.fruits.FRUITS, {"banana": missing}):
            analysis = analyse_image(first_photo("Ripe").read_bytes(), fruit="banana")

        self.assertGreaterEqual(len(analysis.apples), 1)
        for result in analysis.apples:
            self.assertEqual(result.label, "Unavailable")
            self.assertIn("not found", result.classification_error)
        self.assertEqual(analysis.fruit, "banana")

    def test_diagonal_banana_gets_level_stage(self):
        photos = sample_photos(5)
        level = [largest_banana(turned(photo, 0)) for photo in photos]
        diagonal = [largest_banana(turned(photo, 45)) for photo in photos]
        self.assertNotIn(None, level + diagonal)
        # Cut out turned level, not as a mostly-background square.
        for photo, a, b in zip(photos, level, diagonal):
            with self.subTest(photo=photo.name):
                self.assertAlmostEqual(
                    elongation(b.crop), elongation(a.crop), delta=0.25 * elongation(a.crop)
                )
        differ = [
            f"{photo.name}: {a.label} vs {b.label}"
            for photo, a, b in zip(photos, level, diagonal) if a.label != b.label
        ]
        self.assertLessEqual(len(differ), 2, differ)

    def test_banana_model_classes(self):
        payload = joblib.load(BANANA.model_path)
        self.assertEqual(
            set(payload["label_encoder"].classes_),
            {"Half-ripe", "Not Banana", "Overripe", "Ripe", "Unripe"},
        )

        photo = first_photo("Ripe")
        preprocessing, _, detections, _, _ = detect_apples(
            decode_image(photo.read_bytes()), fruit="banana"
        )
        crop = crop_apple(preprocessing, detections[0]["bbox"])
        self.assertIn(predict_ripeness(crop, fruit="banana")["label"], BANANA.stages)


if __name__ == "__main__":
    unittest.main()
