"""Common invariants for the independent million-passage reconstruction."""
import hashlib, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")

def read(path):
    return json.loads(path.read_bytes())

PINS = read(HERE / "pins.json")

def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def verify(path, expected):
    actual = sha(path)
    check(actual == expected, (path, actual, expected))
    return actual

def put(path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_bytes(json.dumps(data, indent=2, allow_nan=False).encode() + b"\n")
    temp.replace(path)

def norm(text):
    return " ".join(text.lower().split())

def validate_raw(raw):
    return {name: verify(raw / name, entry["sha256"]) for name, entry in PINS["sources"].items()}

def save_array(path, value, expected):
    import numpy as np
    temp = path.with_suffix(".partial.npy")
    np.save(temp, value, allow_pickle=False)
    verify(temp, expected)
    temp.replace(path)

def separate(output, *inputs):
    """Do not mix jobs, generated content, raw inputs and the repository."""
    path = output.resolve()
    for base in (HERE.parent, *inputs):
        source = base.resolve()
        check(not path.is_relative_to(source) and not source.is_relative_to(path),
              "Use a separate output directory outside the repository and source inputs")
