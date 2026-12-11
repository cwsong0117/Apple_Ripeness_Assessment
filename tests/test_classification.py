"""Classification with the picked fruit's model."""
import dataclasses
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import module.fruits  # noqa: E402
from module.fruits import BANANA  # noqa: E402
from UI.image_pipeline import analyse_image  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
