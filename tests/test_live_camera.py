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
from test_classification import largest_banana, sample_photos  # noqa: E402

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


# Wooden desk tops (in banana colours) that run out of the frame, as a webcam sees them.
DESKS = {
    "level": [(0, 192), (639, 192), (639, 479), (0, 479)],
    "perspective": [(120, 192), (519, 192), (639, 479), (0, 479)],
    "tilted": [(0, 150), (639, 240), (639, 479), (0, 479)],
}


def desk_frame(desk: list[tuple[int, int]]) -> np.ndarray:
    """A yellow banana-like ellipse lying on a wooden desk."""
    frame = grey_frame()
    cv2.fillPoly(frame, [np.array(desk, np.int32)], (60, 100, 150))
    cv2.ellipse(frame, (320, 330), (150, 35), 0, 0, 360, (40, 200, 230), -1)
    return frame


def live_banana_outcome(frame: np.ndarray):
    """What one live detection cycle's classifier says about the largest banana."""
    processor = ApplePredictionProcessor(BANANA)
    cv2.setRNGSeed(0)
    processor._run_detection(frame)
    if not processor._tracks:
        return None
    return max(processor._tracks.values(), key=lambda t: t.bbox[2] * t.bbox[3]).recent[-1]


class LiveCameraTest(unittest.TestCase):
    def test_live_banana_box(self):
        boxes = ApplePredictionProcessor(BANANA)._detect_apple_boxes(banana_frame())
        self.assertEqual(len(boxes), 1)
        x, y, w, h = boxes[0]
        self.assertTrue(x <= 320 <= x + w and y <= 240 <= y + h)
        self.assertEqual(len(ApplePredictionProcessor(APPLE)._detect_apple_boxes(banana_frame())), 0)

    def test_live_banana_on_desk(self):
        for name, desk in DESKS.items():
            with self.subTest(desk=name):
                boxes = ApplePredictionProcessor(BANANA)._detect_apple_boxes(desk_frame(desk))
                self.assertEqual(len(boxes), 1)
                x, y, w, h = boxes[0]
                self.assertTrue(x <= 320 <= x + w and y <= 330 <= y + h)
                self.assertLess(w, 400)  # the banana's box, not the desk's

    def test_live_round_fruit_not_banana(self):
        self.assertEqual(len(ApplePredictionProcessor(BANANA)._detect_apple_boxes(disc_frame())), 0)
        self.assertEqual(len(ApplePredictionProcessor(APPLE)._detect_apple_boxes(disc_frame())), 1)

    @unittest.skipUnless(BANANA_DATASET.is_dir(), "banana dataset not downloaded")
    def test_live_stage_matches_photo(self):
        differ = []
        for photo in sample_photos(6):
            data = photo.read_bytes()
            still = largest_banana(data).label
            live = live_banana_outcome(decode_image(data))
            if live is None or live[0] != still:
                differ.append(f"{photo.name}: photo {still}, live {live}")
        # A few bananas sit between two stages, where a one-pixel change flips them.
        self.assertLessEqual(len(differ), 5, differ)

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
