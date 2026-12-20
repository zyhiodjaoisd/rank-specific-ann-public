import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

entry = Path(__file__).resolve().parents[1] / "reproduce.py"
spec = importlib.util.spec_from_file_location("reproduce", entry)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class EntryTests(unittest.TestCase):
    def test_frozen_tables(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            runner.quick()
        self.assertIn("540 choices", log.getvalue())
        self.assertIn("6.963 ms", log.getvalue())
        self.assertIn("70.2%", log.getvalue())

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                runner.run("verify", Path(tmp), Path(tmp))

    def test_altered_archive_stops_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner.subprocess, "run") as command:
            base = Path(tmp)
            (base / runner.REPLAY).write_bytes(b"deliberately incorrect test data")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                runner.run("full", base, base)
            command.assert_not_called()
            self.assertEqual(len(list(base.iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
