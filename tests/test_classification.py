"""Classification with the picked fruit's model."""
import dataclasses
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

import module.fruits  # noqa: E402
from module.classification import predict_ripeness  # noqa: E402
from module.fruits import BANANA  # noqa: E402
from UI.image_pipeline import analyse_image, crop_apple, decode_image, detect_apples  # noqa: E402

BANANA_DATASET = ROOT / "Banana Ripeness Dataset"


def first_photo(stage: str) -> Path:
    return sorted((BANANA_DATASET / stage).glob("*.jpg"))[0]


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
