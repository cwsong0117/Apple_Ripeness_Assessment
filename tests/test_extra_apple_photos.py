"""The one-off script that turns orchard photos into candidate extra apple photos."""
import importlib.util
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# The script's folder name has a space, so it is loaded by path.
_spec = importlib.util.spec_from_file_location(
    "make_extra_apple_photos", ROOT / "Model Training" / "make_extra_apple_photos.py"
)
PHOTOS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PHOTOS)


def circle(center: tuple[int, int], radius: int) -> np.ndarray:
    return cv2.ellipse2Poly(center, (radius, radius), 0, 0, 360, 5)


def bitten(center: tuple[int, int], radius: int) -> np.ndarray:
    """A circle with a quarter missing, as when a leaf hides part of an apple."""
    arc = cv2.ellipse2Poly(center, (radius, radius), 0, 0, 270, 5)
    return np.vstack([arc, [center]]).astype(np.int32)


class CutOutTest(unittest.TestCase):
    def test_cut_out_puts_the_apple_on_white_with_a_small_margin(self):
        image = np.full((200, 200, 3), (0, 180, 0), np.uint8)
        cv2.circle(image, (100, 100), 40, (0, 0, 255), -1)

        cut = PHOTOS.cut_out(image, circle((100, 100), 40))

        self.assertEqual(cut.shape[0], cut.shape[1])
        self.assertLessEqual(abs(cut.shape[0] - round(81 / PHOTOS.FILL)), 2)
        self.assertEqual(cut[0, 0].tolist(), [255, 255, 255])
        self.assertEqual(cut[cut.shape[0] // 2, cut.shape[1] // 2].tolist(), [0, 0, 255])

    def test_usable_outline_keeps_whole_apples_only(self):
        self.assertTrue(PHOTOS.usable_outline(circle((150, 150), 50), 300, 300))
        self.assertFalse(PHOTOS.usable_outline(circle((150, 150), 30), 300, 300))  # too small
        self.assertFalse(PHOTOS.usable_outline(circle((45, 150), 50), 300, 300))  # cut off by the edge
        self.assertFalse(PHOTOS.usable_outline(bitten((150, 150), 50), 300, 300))  # a quarter hidden


class SelectionTest(unittest.TestCase):
    def test_pick_apples_takes_the_largest_first_up_to_each_stage_cap(self):
        apples = [(80, "IMG_40", "40%"), (100, "IMG_1", "40%"), (90, "IMG_20", "40%"), (70, "IMG_60", "60%")]
        self.assertEqual(PHOTOS.pick_apples(apples, {}, {"40%": 2, "60%": 1}), [1, 2, 3])

    def test_pick_apples_skips_photos_that_may_show_a_kept_apple(self):
        def kept(*stems, copies=None):
            apples = [(100 - i, stem, "40%") for i, stem in enumerate(stems)]  # largest first
            return [stems[i] for i in PHOTOS.pick_apples(apples, copies or {}, {"40%": 99})]

        self.assertEqual(kept("IMG_10", "IMG_10"), ["IMG_10"])  # one apple per photo
        self.assertEqual(kept("IMG_10", "IMG_13", "IMG_14"), ["IMG_10", "IMG_14"])  # 13 is a neighbour
        self.assertEqual(kept("IMG_10", "10", "photo_a", "photo_b"), ["IMG_10", "10", "photo_a", "photo_b"])
        # Copies were saved with digits added: camera photos have four digits, numbered frames three.
        self.assertEqual(kept("IMG_12740", "IMG_1276"), ["IMG_12740"])
        self.assertEqual(kept("IMG_15601", "IMG_1562"), ["IMG_15601"])
        self.assertEqual(kept("1020", "1050", "1080"), ["1020", "1080"])  # frames 102, 105, 108
        self.assertEqual(kept("130", "15"), ["130"])  # 130 may be frame 13 with a 0 added
        copies = {"125": 0, "217": 0}  # one photo saved under two numbers
        self.assertEqual(kept("125", "219", copies=copies), ["125"])
        self.assertEqual(kept("219", "125", copies=copies), ["219"])

    def test_first_sort_follows_the_orchard_label_then_redness(self):
        self.assertEqual(PHOTOS.first_sort("immature apple", 5.0), "40%")
        self.assertEqual(
            [PHOTOS.first_sort("semi-mature apple", a) for a in (-6, 0, 12)], ["40%", "60%", "80%"]
        )
        self.assertEqual([PHOTOS.first_sort("mature apple", a) for a in (29, 30)], ["80%", "100%"])

    def test_unlabelled_broken_and_augmented_entries_are_skipped(self):
        def region(xs, ys, label=None):
            return {
                "shape_attributes": {"name": "polyline", "all_points_x": xs, "all_points_y": ys},
                "region_attributes": {"name": label} if label else {},
            }

        entry = {"filename": "IMG_5407.jpg", "regions": [
            region([0, 10, 10, 0], [0, 0, 10, 10], "mature apple"),
            region([0, 10, 10], [0, 0, 10]),
            region([0, 10], [0, 0], "immature apple"),
        ]}
        self.assertEqual([label for label, _ in PHOTOS.apple_outlines(entry)], ["mature apple"])
        self.assertTrue(PHOTOS.is_augmented_copy("IMG_5407_noise"))
        self.assertTrue(PHOTOS.is_augmented_copy("1170_brightness"))
        self.assertFalse(PHOTOS.is_augmented_copy("IMG_5407"))


if __name__ == "__main__":
    unittest.main()
