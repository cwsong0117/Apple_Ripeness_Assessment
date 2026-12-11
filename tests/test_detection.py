"""Still-image detection with per-fruit profiles."""
import random
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from module.fruits import APPLE, BANANA, get_profile  # noqa: E402
from module.object_detection import detect_objects  # noqa: E402
from UI.image_pipeline import decode_image, detect_apples  # noqa: E402

BANANA_DATASET = ROOT / "Banana Ripeness Dataset"
APPLE_DATASET = ROOT / "Apple Ripeness Levels Image Dataset"


def banana(angle: float) -> np.ndarray:
    """A yellow banana-like ellipse on white, the way a segmented photo looks."""
    image = np.full((320, 480, 3), 255, np.uint8)
    cv2.ellipse(image, (240, 160), (110, 28), angle, 0, 360, (40, 200, 230), -1)
    return image


def disc() -> np.ndarray:
    """A red apple-like disc on white."""
    image = np.full((320, 480, 3), 255, np.uint8)
    cv2.circle(image, (240, 160), 60, (40, 40, 200), -1)
    return image


def boxes_for(photo: Path, fruit: str) -> list:
    return detect_apples(decode_image(photo.read_bytes()), fruit=fruit)[2]


class DetectionTest(unittest.TestCase):
    def test_banana_profile_finds_rotated_banana(self):
        for angle in (0, 45, 90):
            with self.subTest(angle=angle):
                self.assertEqual(len(detect_objects(banana(angle), BANANA)[0]), 1)

    def test_apple_profile_rejects_banana_shape(self):
        for angle in (0, 45, 90):
            with self.subTest(angle=angle):
                self.assertEqual(len(detect_objects(banana(angle), APPLE)[0]), 0)

    def test_banana_profile_rejects_round_fruit(self):
        self.assertEqual(len(detect_objects(disc(), BANANA)[0]), 0)
        self.assertEqual(len(detect_objects(disc(), APPLE)[0]), 1)

    @unittest.skipUnless(BANANA_DATASET.is_dir(), "banana dataset not downloaded")
    def test_banana_dataset_detection_rate(self):
        rng = random.Random(1)
        boxed = 0
        for stage in sorted(p for p in BANANA_DATASET.iterdir() if p.is_dir()):
            for photo in rng.sample(sorted(stage.glob("*.jpg")), 25):
                boxed += bool(boxes_for(photo, "banana"))
        self.assertGreaterEqual(boxed, 97)

    def test_apples_not_boxed_in_banana_mode(self):
        photos = [
            photo
            for class_dir in sorted(p for p in APPLE_DATASET.iterdir() if p.is_dir())
            for photo in sorted(class_dir.iterdir())[:2]
        ]
        self.assertEqual(len(photos), 12)
        boxed_in_banana_mode = sum(bool(boxes_for(photo, "banana")) for photo in photos)
        self.assertLessEqual(boxed_in_banana_mode, 2)

    def test_profiles(self):
        self.assertIs(get_profile(None), APPLE)
        self.assertIs(get_profile("banana"), BANANA)
        with self.assertRaises(KeyError):
            get_profile("kiwi")
        self.assertEqual(BANANA.history_label("Ripe"), "Banana: Ripe")
        self.assertEqual(APPLE.history_label("80%"), "80%")


if __name__ == "__main__":
    unittest.main()
