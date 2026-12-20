"""Test the first 10,000 public inputs on the historical CUDA stack."""
from pathlib import Path
import runpy
import sys

def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python check_encoder.py JOB")
    job = Path(sys.argv[1]).resolve()
    lib = Path(__file__).resolve().parent / "rebuild"
    sys.path.insert(0, str(lib))
    from shared import PINS, check, verify
    root = lib.parent
    check(job != root and root not in job.parents and job not in root.parents, "use a separate job")
    check((job/"public-build.txt").read_bytes() == PINS["logical_sha"].encode(), "public job")
    source = job / "tokens" / "0.npy"
    pin = PINS["blocks"][source.name]
    verify(source, pin["input"])
    enc = runpy.run_path(str(lib / "encode.py"))
    with enc["torch"].inference_mode():
        result = enc["embed"](enc["np"].load(source, allow_pickle=False))
    check(result.shape == (10000, 384) and enc["blocksha"](result) == pin["output"],
          "first block differs from the recorded FP32 encoding")
    print("PASS 10000 x 384 FP32", pin["output"])

if __name__ == "__main__":
    main()
