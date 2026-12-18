"""supabase/setup.sql creates every column and bucket the history code uses."""
import io
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "UI"))

import analysis_repository  # noqa: E402

SETUP_SQL = ROOT / "supabase" / "setup.sql"


def created_columns(sql: str, table: str) -> set[str]:
    """Column names in the script's ``create table`` for ``table``."""
    body = re.search(rf"create table if not exists public\.{table} \((.*?)\n\);", sql, re.S)
    lines = body.group(1).splitlines() if body else []
    return {line.split()[0] for line in lines if line.strip() and not line.lstrip().startswith("--")}


class SupabaseSetupTest(unittest.TestCase):
    def test_setup_creates_what_history_uses(self):
        self.assertTrue(SETUP_SQL.exists(), "supabase/setup.sql is missing")
        sql = SETUP_SQL.read_text(encoding="utf-8")

        png = io.BytesIO()
        Image.new("RGB", (2, 2)).save(png, "PNG")
        banana = SimpleNamespace(
            apple_id=1, label="Ripe", confidence=0.9,
            probabilities={"Ripe": 0.9}, classification_error=None,
        )
        analysis = SimpleNamespace(apples=[banana], detection_message="Found 1 banana(s)", fruit="banana")
        client = mock.MagicMock()
        with mock.patch.object(analysis_repository, "current_user_id", return_value="user-1"), \
                mock.patch.object(analysis_repository, "authenticated_supabase_client", return_value=client):
            analysis_repository.save_analysis(image_bytes=png.getvalue(), input_method="upload", analysis=analysis)
            analysis_repository.list_analyses()

        tables = [call.args[0] for call in client.table.call_args_list]
        self.assertEqual(tables, ["analyses", "analysis_results", "analyses"])
        parent, results = (call.args[0] for call in client.table.return_value.insert.call_args_list)
        select = client.table.return_value.select.call_args.args[0]
        nested = dict(re.findall(r"(\w+)\(([^)]*)\)", select))
        top_level = re.sub(r"\w+\([^)]*\)", "", select)
        used = {
            "analyses": set(parent) | {c for c in top_level.split(",") if c},
            "analysis_results": set(results[0]) | set(nested["analysis_results"].split(",")),
        }

        for table, columns in used.items():
            self.assertLessEqual(columns, created_columns(sql, table), table)
            self.assertIn(f"alter table public.{table} enable row level security", sql)
        self.assertIn(f"values ('{analysis_repository.APPLE_IMAGES_BUCKET}'", sql)


if __name__ == "__main__":
    unittest.main()
