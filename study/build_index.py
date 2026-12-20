"""Fit one main index. Use documents for the reload test. No study query files required."""
import argparse
import os
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("seed", type=int, choices=[11, 23, 37])
    parser.add_argument("arm", choices=list("PCDE"))
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "6" if args.arm == "P" else "1"
    sys.path.insert(0, str(Path(__file__).resolve().parent / "rebuild"))
    from shared import PINS, check, separate, verify
    import numpy as np
    from indexes import recipe, restore

    job = args.job.resolve()
    separate(job)
    check((job/"public-build.txt").read_bytes() == PINS["logical_sha"].encode(), "use a public job")
    verify(job/"fp32.npy", PINS["db"])
    docs = np.load(job/"fp32.npy", mmap_mode="r", allow_pickle=False)
    check(docs.shape == (1000000,384) and docs.dtype == np.float32, "document matrix")
    # This is a serialization check. Probe vectors come from the indexed corpus.
    probes = docs[:64].copy()
    index, meta = recipe(job, args.seed, args.arm, docs, probes)
    check(index.ntotal == len(docs), "index length")
    result = index.search(probes, 5)[1]
    check(result.shape == (64,5) and result.min() >= 0, "document probes")
    if args.export:
        dest = args.export.resolve()
        check(dest.parent == job and dest.suffix == ".index" and not dest.exists(),
              "new .index file in job required")
        restore(job, meta, docs, dest)
    print("PASS", args.seed, args.arm, index.ntotal, "vectors, 64 document probes",
          "archive_identical", meta["archive_identical"])

if __name__ == "__main__":
    main()
