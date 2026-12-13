"""The training script's near-copy grouping and copy removal."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The trainer's folder name has a space, so it is loaded by path.
_spec = importlib.util.spec_from_file_location(
    "train_final_model", ROOT / "Model Training" / "train_final_model.py"
)
TRAIN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TRAIN)


def smooth_image(seed: int) -> np.ndarray:
    """Blurred random noise: broad shading whose gradient hash is stable."""
    noise = np.random.default_rng(seed).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 8)


class NearCopyGroupsTest(unittest.TestCase):
    def test_rotated_and_mirrored_copies_join_the_original(self):
        image = smooth_image(1)
        pictures = {
            "original": image,
            "rotated": np.rot90(image),
            "mirrored": np.fliplr(image),
            "other": smooth_image(2),
        }
        with tempfile.TemporaryDirectory() as folder:
            paths = {name: Path(folder) / f"{name}.png" for name in pictures}
            for name, picture in pictures.items():
                cv2.imwrite(str(paths[name]), np.ascontiguousarray(picture))
            paths["broken"] = Path(folder) / "broken.jpg"
            paths["broken"].write_text("not an image")

            groups = TRAIN.near_copy_groups([
                paths["original"], paths["rotated"], paths["mirrored"],
                paths["other"], paths["original"], paths["broken"],
            ])

        self.assertEqual(len({groups[0], groups[1], groups[2], groups[4]}), 1)
        self.assertNotEqual(groups[3], groups[0])
        self.assertEqual(len(set(groups[[0, 3, 5]])), 3)


class FirstFilePerGroupTest(unittest.TestCase):
    def test_keeps_one_file_per_group_and_label_with_all_its_crops(self):
        a, b, c, d = (Path(name) for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"))
        mask = TRAIN.first_file_per_group(
            [a, a, b, c, d], np.array([0, 0, 0, 1, 0]), np.array(["x", "x", "x", "y", "z"])
        )
        self.assertEqual(mask.tolist(), [True, True, False, True, True])


if __name__ == "__main__":
    unittest.main()
