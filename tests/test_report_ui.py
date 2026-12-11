"""Fruit picker state, banana result ordering and banana report text."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from module.fruits import APPLE, BANANA  # noqa: E402
from module.report import _build_prompt, _fallback_sections, summarize_results  # noqa: E402
from UI.interface import (  # noqa: E402
    _clear_analysis_state,
    _ordered_probabilities,
    _saved_profile,
    _selected_fruit,
)


def summary_of(label: str, probabilities: dict) -> dict:
    return summarize_results(
        [{"apple_id": 1, "label": label, "confidence": 0.9, "probabilities": probabilities}]
    )


class ReportUiTest(unittest.TestCase):
    def test_selected_fruit(self):
        self.assertEqual(_selected_fruit({}), "apple")
        self.assertEqual(_selected_fruit({"scan_fruit": None}), "apple")
        self.assertEqual(_selected_fruit({"scan_fruit": "banana"}), "banana")

    def test_clear_state_drops_report_hash(self):
        state = {"analysis_report_hash": "x"}
        _clear_analysis_state(state)
        self.assertNotIn("analysis_report_hash", state)

    def test_banana_probability_order(self):
        self.assertEqual(
            _ordered_probabilities({"Ripe": 0.5, "Unripe": 0.2, "Overripe": 0.3}, BANANA.stages),
            [("Unripe", 0.2), ("Ripe", 0.5), ("Overripe", 0.3)],
        )

    def test_banana_prompt(self):
        prompt = _build_prompt("single", summary_of("Ripe", {"Ripe": 0.9, "Unripe": 0.1}), BANANA)
        self.assertIn("banana ripeness", prompt)
        self.assertIn("Banana 1:", prompt)
        self.assertNotIn("apple", prompt.lower())

    def test_apple_prompt_wording_kept(self):
        prompt = _build_prompt("single", summary_of("80%", {"80%": 0.9, "60%": 0.1}), APPLE)
        self.assertIn("an apple ripeness", prompt)
        self.assertIn("Apple 1:", prompt)

    def test_saved_profile_from_history_labels(self):
        self.assertIs(_saved_profile([{"ripeness_label": "Banana: Ripe"}]), BANANA)
        self.assertIs(_saved_profile([{"ripeness_label": "80%"}]), APPLE)
        self.assertIs(_saved_profile([]), APPLE)

    def test_banana_fallback_text(self):
        for summary in (summarize_results([]), summary_of("Ripe", {"Ripe": 0.9, "Unripe": 0.1})):
            sections = _fallback_sections("single", summary, BANANA)
            text = " ".join(sections.values()).lower()
            self.assertIn("banana", text)
            self.assertNotIn("apple", text)


if __name__ == "__main__":
    unittest.main()
