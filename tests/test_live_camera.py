"""Live-camera detection with per-fruit profiles."""
import statistics
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from module.fruits import APPLE, BANANA  # noqa: E402
from module.Module1.live_camera import ApplePredictionProcessor  # noqa: E402
from module.Module1.preprocessing import create_banana_candidate_mask  # noqa: E402
from UI.image_pipeline import decode_image, detect_apples  # noqa: E402

BANANA_DATASET = ROOT / "Banana Ripeness Dataset"


def grey_frame() -> np.ndarray:
    return np.full((480, 640, 3), 128, np.uint8)


def banana_frame() -> np.ndarray:
    """A yellow banana-like ellipse held at 30 degrees in a camera frame."""
    frame = grey_frame()
    cv2.ellipse(frame, (320, 240), (150, 38), 30, 0, 360, (40, 200, 230), -1)
    return frame


def disc_frame() -> np.ndarray:
    """A red apple-like disc in a camera frame."""
    frame = grey_frame()
    cv2.circle(frame, (320, 240), 70, (40, 40, 200), -1)
    return frame


class LiveCameraTest(unittest.TestCase):
    def test_live_banana_box(self):
        boxes = ApplePredictionProcessor(BANANA)._detect_apple_boxes(banana_frame())
        self.assertEqual(len(boxes), 1)
        x, y, w, h = boxes[0]
        self.assertTrue(x <= 320 <= x + w and y <= 240 <= y + h)
        self.assertEqual(len(ApplePredictionProcessor(APPLE)._detect_apple_boxes(banana_frame())), 0)

    def test_live_round_fruit_not_banana(self):
        self.assertEqual(len(ApplePredictionProcessor(BANANA)._detect_apple_boxes(disc_frame())), 0)
        self.assertEqual(len(ApplePredictionProcessor(APPLE)._detect_apple_boxes(disc_frame())), 1)

    @unittest.skipUnless(BANANA_DATASET.is_dir(), "banana dataset not downloaded")
    def test_banana_colour_mask_coverage(self):
        for stage in sorted(p for p in BANANA_DATASET.iterdir() if p.is_dir()):
            shares = []
            for photo in sorted(stage.glob("*.jpg"))[:10]:
                _, processed, detections, _, _ = detect_apples(
                    decode_image(photo.read_bytes()), fruit="banana"
                )
                x, y, w, h = max(detections, key=lambda d: d["bbox"][2] * d["bbox"][3])["bbox"]
                region = processed[y:y + h, x:x + w]
                banana = region.min(axis=2) < 250  # the segmented background is white
                coloured = create_banana_candidate_mask(region) > 0
                shares.append((banana & coloured).sum() / banana.sum())
            with self.subTest(stage=stage.name):
                self.assertGreaterEqual(statistics.median(shares), 0.90)


if __name__ == "__main__":
    unittest.main()
