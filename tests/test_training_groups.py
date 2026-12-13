"""The training script's near-copy grouping, copy removal and honest scoring."""
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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


def fruit_on_backdrop(center, axes, angle, arc, thickness, colour) -> np.ndarray:
    """A curved fruit on a plain grey backdrop lit by a lamp at the top left, as in studio photos."""
    rows, columns = np.mgrid[0:300, 0:400]
    shade = 215 - 0.16 * np.hypot(rows - 40, columns - 60)
    picture = np.dstack([shade] * 3).clip(0, 255).astype(np.uint8)
    cv2.ellipse(picture, center, axes, angle, arc[0], arc[1], colour, thickness)
    return picture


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

    def test_different_fruits_on_the_same_backdrop_stay_apart(self):
        # A coarse fingerprint of fruit on one plain backdrop is mostly the backdrop's
        # shading: these two were 2 of 64 bits apart, as were 318 different bananas.
        yellow = fruit_on_backdrop((250, 129), (101, 22), -9, (29, 155), 31, (60, 200, 225))
        brown = fruit_on_backdrop((202, 165), (106, 51), -8, (16, 162), 16, (40, 80, 110))
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("yellow.png", "brown.png", "yellow_mirrored.png")]
            for path, picture in zip(paths, (yellow, brown, np.fliplr(yellow))):
                cv2.imwrite(str(path), np.ascontiguousarray(picture))
            groups = TRAIN.near_copy_groups(paths)

        self.assertNotEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])


class FirstFilePerGroupTest(unittest.TestCase):
    def test_keeps_one_file_per_group_and_label_with_all_its_crops(self):
        a, b, c, d = (Path(name) for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"))
        mask = TRAIN.first_file_per_group(
            [a, a, b, c, d], np.array([0, 0, 0, 1, 0]), np.array(["x", "x", "x", "y", "z"])
        )
        self.assertEqual(mask.tolist(), [True, True, False, True, True])


class TrainingGroupsTest(unittest.TestCase):
    def test_each_extra_photo_is_a_group_of_its_own(self):
        image = smooth_image(1)
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{name}.png" for name in ("original", "rotated", "extra1", "extra2")]
            for path, picture in zip(paths, (image, np.rot90(image), image, image)):
                cv2.imwrite(str(path), np.ascontiguousarray(picture))
            original, rotated, extra1, extra2 = paths

            groups = TRAIN.training_groups(
                [original, rotated, extra1, extra2, extra1], np.array([False, False, True, True, True])
            )

        self.assertEqual(groups[0], groups[1])  # copies among the dataset photos still join
        self.assertEqual(groups[2], groups[4])  # every crop of one extra photo stays together
        self.assertEqual(len({groups[0], groups[2], groups[3]}), 3)  # extras look alike, yet stay apart


class HonestScoreTest(unittest.TestCase):
    def test_stage_scores_average_over_stages_and_count_near_misses(self):
        scores = TRAIN.stage_scores(np.array(["A", "A", "B", "C"]), np.array(["A", "B", "B", "A"]), ("A", "B", "C"))
        self.assertAlmostEqual(scores["A"], 0.5)
        self.assertAlmostEqual(scores["B"], 1.0)
        self.assertAlmostEqual(scores["C"], 0.0)
        self.assertAlmostEqual(scores["mean"], 0.5)
        self.assertAlmostEqual(scores["within_one"], 2 / 3)

    def test_report_honest_accuracy_scores_original_and_extra_photos_apart(self):
        # Stage names whose alphabetical order differs from the ripeness order.
        centres = {"Unripe": (0, 0), "Ripe": (10, 0), "Overripe": (20, 0), "Not Fruit": (0, 10)}
        y = np.repeat(list(centres), 20)
        X = np.array([centres[label] for label in y]) + np.random.default_rng(0).normal(0, 0.1, (len(y), 2))
        is_extra = np.isin(np.arange(len(y)), [0, 1, 2, 20, 21, 22])  # three Unripe and three Ripe
        pipeline = Pipeline([("scaler", StandardScaler()), ("svm", SVC(probability=True, random_state=0))])
        profile = SimpleNamespace(stages=("Unripe", "Ripe", "Overripe"), reject_label="Not Fruit")

        with contextlib.redirect_stdout(io.StringIO()):
            scores = TRAIN.report_honest_accuracy(pipeline, X, y, np.arange(len(y)), is_extra, profile, seeds=2)
            plain = TRAIN.report_honest_accuracy(
                pipeline, X, y, np.arange(len(y)), np.zeros(len(y), bool), profile, seeds=1
            )

        self.assertEqual(scores, {"original_mean": 1.0, "extra_mean": 1.0})
        self.assertEqual(plain["original_mean"], 1.0)
        self.assertTrue(np.isnan(plain["extra_mean"]))


if __name__ == "__main__":
    unittest.main()
