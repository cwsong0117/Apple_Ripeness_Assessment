"""Apple results must not change while other fruits are added."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_apple_golden import GOLDEN, ROOT, golden_photos, snapshot  # noqa: E402


class AppleUnchangedTest(unittest.TestCase):
    def test_matches_golden(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(
            [record["photo"] for record in golden],
            [photo.relative_to(ROOT).as_posix() for photo in golden_photos()],
        )
        for expected in golden:
            actual = snapshot(ROOT / expected["photo"])
            with self.subTest(photo=expected["photo"]):
                self.assertEqual(actual["boxes"], expected["boxes"])
                self.assertEqual(actual["live_boxes"], expected["live_boxes"])
                self.assertEqual(actual["message"], expected["message"])
                self.assertEqual(
                    [(label, is_apple) for label, _, is_apple in actual["predictions"]],
                    [(label, is_apple) for label, _, is_apple in expected["predictions"]],
                )
                for (_, got, _), (_, want, _) in zip(
                    actual["predictions"], expected["predictions"]
                ):
                    self.assertLess(abs(got - want), 1e-6)


if __name__ == "__main__":
    unittest.main()
