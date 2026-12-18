"""Signing out leaves nothing of the signed-in visitor for the next guest."""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "UI"))

import login  # noqa: E402


class FakeSessionState(dict):
    """Stands in for st.session_state: a dict that also allows state.name access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class LogoutTest(unittest.TestCase):
    def test_logout_leaves_nothing_for_the_next_guest(self):
        state = FakeSessionState({
            login.AUTH_SESSION_KEY: {"access_token": "access", "refresh_token": "refresh"},
            "guest_mode": False,
            "apple_images": ["the signed-in visitor's upload"],
            "apple-photo-camera": "the signed-in visitor's camera photo",
            "analysis_input_hash": "hash of that photo",
            "analysis_batch_results": ["its ripeness result"],
            "analysis_report_pdf": b"%PDF its report",
        })

        with mock.patch.object(login.st, "session_state", state), \
                mock.patch.object(login, "_create_supabase_client") as create_client:
            login.logout()

        self.assertEqual(dict(state), {"guest_mode": False})
        create_client.return_value.auth.sign_out.assert_called_once_with({"scope": "local"})


if __name__ == "__main__":
    unittest.main()
