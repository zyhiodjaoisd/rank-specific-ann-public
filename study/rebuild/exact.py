"""Exhaustive float64 inner products, with lower canonical document ID first on ties."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "6"
import sys, time
from pathlib import Path
import numpy as np
from shared import PINS, check, put, save_array, sha, verify
from indexes import arrays, digest

def top16(row):
    cutoff = np.partition(row, -16)[-16]
    keep = np.flatnonzero(row >= cutoff)
    return keep[np.lexsort((keep, -row[keep]))[:16]]

def exact(out):
    docs, q = arrays(out)
    t = time.monotonic()
    vectors = np.ascontiguousarray(docs, dtype=np.float64)
    queries = q.astype(np.float64)
    ids = np.empty((len(q),16), np.int32)
    scores = np.empty(ids.shape, np.float64)
    for j in range(0, len(q), 128):
        sim = queries[j:j+128] @ vectors.T
        for i, row in enumerate(sim, j):
            ix = top16(row)
            ids[i] = ix
            scores[i] = row[ix]
        del sim
        if j % 1024 == 0:
            print("exact", j, flush=True)
    check(np.isfinite(scores).all() and np.all(np.diff(scores, axis=1) <= 0), "ordering")
    check(digest(ids) == PINS["exact_ids"], "exact ID drift")
    ties = [int(np.sum(scores[:,k-1]-scores[:,k] <= 1e-12)) for k in (1,5,15)]
    check(ties == [1,1,2], ("reference ties", ties))
    save_array(out / "exact.npy", ids[np.r_[0:358,1558:3558], :5], PINS["exact5"])
    path = out / "fp32_exact.npz"
    tmp = out / "exact.partial.npz"
    np.savez_compressed(tmp, ids=ids, scores=scores)
    tmp.replace(path)
    sig = sha(path)
    put(out / "exact.json", dict(sha=sig, archive_identical=sig == PINS["exact"],
        id_sha=digest(ids), score_sha=digest(scores), scores_identical=digest(scores) == PINS["exact_scores"],
        ties=ties, queries=len(ids), seconds=time.monotonic()-t))
    print("PASS exact IDs", len(ids), "ties", ties, "archive_identical", sig == PINS["exact"])

if __name__ == "__main__":
    exact(Path(sys.argv[1]))
