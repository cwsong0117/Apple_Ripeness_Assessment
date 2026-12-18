"""After an analysis the page shows the result, not the preprocessing steps behind it."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from UI import interface  # noqa: E402

PHOTO = ROOT / "Apple Ripeness Levels Image Dataset" / "100%" / "citra1.jpeg"


def scan_page():
    from UI.interface import main

    main()


class ResultPageTest(unittest.TestCase):
    def test_result_shows_no_preprocessing_steps(self):
        photo = interface.SelectedImage(
            data=PHOTO.read_bytes(), input_method="upload", name=PHOTO.name
        )
        page = AppTest.from_function(scan_page, default_timeout=120)
        page.session_state["guest_mode"] = True

        # The uploader stands in for a browser; with no Gemini key the report uses its offline text.
        with mock.patch.object(interface, "render_scan_input", return_value=[photo]), \
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            page.run()
            next(button for button in page.button if button.label == "Analyse").click().run()

        self.assertFalse(page.exception)
        subheaders = [subheader.value for subheader in page.subheader]
        self.assertIn("Apple #1", subheaders)
        self.assertNotIn("Preprocessing", subheaders)
        self.assertNotIn(
            "View preprocessing stages", [expander.label for expander in page.expander]
        )


if __name__ == "__main__":
    unittest.main()
