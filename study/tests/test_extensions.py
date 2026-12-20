"""Tiny offline checks for the optional extension workflows."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rebuild"))
sys.path.insert(0, str(ROOT))
import reproduce
from shared import separate

class Entry(unittest.TestCase):
    def test_extensions_dispatch(self):
        for cmd in ("history", "readers", "transfer", "scnet", "wiki-legacy"):
            with patch.object(reproduce.subprocess, "run") as run:
                reproduce.rebuild(cmd, ["--help"])
                self.assertEqual(Path(run.call_args.args[0][-2]).name, reproduce.COMMANDS[cmd])

    def test_replay_is_versioned(self):
        old = reproduce.replay_mirror()
        new = reproduce.manifest("SOURCE.sha256")
        self.assertEqual(len(old), 151)
        self.assertNotIn("tools/rebuilt_tables.py", old)
        self.assertNotIn("checks/rebuild.json", old)
        self.assertTrue(old.keys() <= new.keys())
        self.assertNotEqual(old["tools/prepare_transfer.py"], new["tools/prepare_transfer.py"])

    def test_data_separation(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            separate(base/"run", base/"raw")
            for path in (base, base/"raw", base/"raw"/"tmp", ROOT/"tmp"):
                with self.assertRaises(ValueError):
                    separate(path, base/"raw")

    def test_design_contains_no_text(self):
        rows = json.loads((ROOT/"rebuild/t09_candidates.json").read_bytes())
        self.assertEqual(len(rows), 800)
        self.assertEqual(sum(flag for _, _, flag in rows), 42)
        for native, pool, flag in rows:
            self.assertIs(type(flag), bool)
            self.assertFalse(set(native) & set(pool))
            self.assertEqual(pool, sorted(set(pool)))
            self.assertTrue(all(type(k) is int and 0 <= k < 1000000 for k in native+pool))

@unittest.skipUnless(importlib.util.find_spec("numpy"), "Optional numerical stack")
class Service(unittest.TestCase):
    def test_original_order_and_wrong_bytes(self):
        import numpy as np
        from scnet import emit, hnsw
        with tempfile.TemporaryDirectory() as d:
            head = Path(d)/"H.head"
            head.write_bytes(b"prefix")
            a = np.arange(6, dtype="f4").reshape(3,2)
            order = np.array([1,2,0])
            expected = b"prefix"+a[order].tobytes()
            pin = {"H.index": hashlib.sha256(expected).hexdigest()}
            result = emit("H.index", hnsw(head, a, order), pin, Path(d))
            self.assertEqual(result["bytes"],len(expected))
            self.assertEqual((Path(d)/"H.index").read_bytes(), expected)
            with self.assertRaises(ValueError):
                emit("H.index",hnsw(head,a,order[::-1]),pin,None)
            with self.assertRaises(FileExistsError):
                emit("H.index",hnsw(head,a,order),pin,Path(d))

    def test_parts(self):
        from scnet_parts import write_part
        b = io.BytesIO()
        write_part(b,[("docs.npy.v2",b"012345",3,3),("file",b"ab",0,None)])
        with zipfile.ZipFile(b) as z:
            self.assertEqual(z.read("docs.npy.v2"),b"345")
            self.assertEqual(z.read("file"),b"ab")
        with self.assertRaises(ValueError):
            write_part(io.BytesIO(),[("short",b"x",0,2)])

    def test_failed_export_never_publishes(self):
        import scnet
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)/"data"
            with patch.object(sys,"argv",["scnet",str(Path(d)/"job"),"--dest",str(dest)]), \
                 patch.object(scnet.shutil,"disk_usage") as space, \
                 patch.object(scnet,"generate",side_effect=ValueError("digest mismatch")):
                space.return_value.free = 100*1024**3
                with self.assertRaisesRegex(ValueError,"digest mismatch"):
                    scnet.main()
            self.assertFalse(dest.exists())
            self.assertEqual(list(Path(d).iterdir()),[])

@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("duckdb","numpy","tokenizers")), "Optional reader stack")
class Reader(unittest.TestCase):
    def test_reject_misaligned_responses(self):
        from readers import logs
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"qwen.jsonl"
            line=json.dumps(dict(u="x",sha="one",prompt_eval_count=222))+"\n"
            prompts={"one":("x","a prompt")}
            for data in ("",line+line,line.replace('"x"','"y"'),line.replace("one","two")):
                f.write_text(data)
                with self.assertRaises(ValueError):
                    logs(f,"qwen",prompts)

if __name__ == "__main__":
    unittest.main()
