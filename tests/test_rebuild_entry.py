"""Keep ordinary repository checks runnable without the optional numerical stack."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reproduce", ROOT / "reproduce.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class RebuildCommands(unittest.TestCase):
    def test_rebuild_dispatch_preserves_paths_and_options(self):
        args = ["--out", "folder with spaces", "--raw", "../raw", "--resume", "--seeds", "23", "37"]
        for action, script in (("rebuild", "run.py"), ("check-rebuild", "verify.py")):
            with patch.object(entry.subprocess, "run") as run:
                entry.rebuild(action, args)
                run.assert_called_once_with(
                    [sys.executable, "-B", "-u", str(ROOT / "rebuild" / script), *args], check=True
                )

    def test_reject_unpinned_or_changed_source(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(entry, "ROOT", Path(folder)), \
                patch.object(entry.subprocess, "run") as run:
            sub = entry.ROOT / "rebuild"
            sub.mkdir()
            (sub / "run.py").write_bytes(b"# replacement")
            h = hashlib.sha256(b"# pinned").hexdigest()
            (entry.ROOT / "SOURCE.sha256").write_bytes((h + "  rebuild/run.py\n").encode())
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                entry.rebuild("rebuild", [])
            (sub / "new.py").write_bytes(b"# extra")
            with self.assertRaisesRegex(ValueError, "inventory"):
                entry.rebuild("rebuild", [])
            run.assert_not_called()

    def test_protocol_and_extension_inventory(self):
        allowed = {"pins.json", "development.json", "exclusions.json", "comparison.json",
                   "archive_mirror.json", "t09_candidates.json", "extension_pins.json",
                   "history_pins.json", "config.json", "build.json"}
        names = {name for name in entry.manifest("SOURCE.sha256") if name.startswith("rebuild/")}
        self.assertEqual({Path(n).name for n in names if n.endswith(".json")}, allowed)
        self.assertTrue(all(Path(n).suffix in {".json", ".md", ".py", ".txt"} for n in names))

    def test_paper_command(self):
        argv = ["reproduce.py", "check-paper", "../job", "--seeds", "11", "23"]
        with patch.object(sys, "argv", argv), patch.object(entry.subprocess, "run") as run:
            entry.main()
            run.assert_called_once_with([sys.executable, "-B", str(ROOT / "tools/rebuilt_tables.py"),
                                         *argv[2:]], check=True)


if __name__ == "__main__":
    unittest.main()
