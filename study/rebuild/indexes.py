"""Build independent Faiss indexes and reload them from the compact representation."""
import os, sys
# The archived PQ trainer and exact reference set this BEFORE loading NumPy or Faiss.
if __name__ == "__main__" and len(sys.argv) >= 4:
    os.environ["OPENBLAS_NUM_THREADS"] = "6" if sys.argv[3] == "P" else "1"
import argparse, hashlib, platform, shutil, time
from pathlib import Path
import faiss
import numpy as np
from shared import PINS, check, put, read, save_array, sha, verify

COUNT, DIM = 1000000, 384
ARMS = {"C": (16,40), "D": (16,200), "E": (32,200)}

def arrays(out):
    verify(out / "fp32.npy", PINS["db"])
    verify(out / "fp32_q.npy", PINS["queries"])
    docs = np.load(out / "fp32.npy", mmap_mode="r")
    q = np.load(out / "fp32_q.npy", allow_pickle=False)
    check(docs.shape == (COUNT,DIM) and q.shape == (3558,DIM), "vector shapes")
    return docs, q

def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()

def train_pq(docs, seed, meta, pin):
    check(os.environ.get("OPENBLAS_NUM_THREADS") == "6", "Set OPENBLAS_NUM_THREADS=6 before imports")
    meta["openblas_threads"] = 6
    sample, init = (13122026,1312) if seed == 11 else (seed,seed)
    ids = np.sort(np.random.default_rng(sample).choice(len(docs), 65536, replace=False))
    check(digest(ids) == pin["train_sha"], "PQ training selection")
    meta.update(train_sha=digest(ids), sample=sample, init=init, nlist=1024, M=48, bits=8,
                train=65536, iterations=15, batch=20000)
    x = docs[ids]
    coarse = faiss.IndexFlatIP(DIM)
    iv = faiss.IndexIVFFlat(coarse, DIM, 1024, faiss.METRIC_INNER_PRODUCT)
    iv.cp.seed = init
    iv.cp.niter = 15
    iv.cp.spherical = True
    iv.train(x)
    cent = faiss.clone_index(coarse)
    h = faiss.IndexIVFPQ(cent, DIM, 1024, 48, 8, faiss.METRIC_INNER_PRODUCT)
    h.pq.cp.seed = init
    h.pq.cp.niter = 15
    h.train(x)
    check(np.array_equal(cent.reconstruct_n(0,1024), coarse.reconstruct_n(0,1024)), "centroids")
    check(any(x is cent for x in h.referenced_objects), "quantizer lifetime")
    for i in range(0, len(docs), 20000):
        h.add(docs[i:i+20000].copy())
    return h

def train_graph(docs, order, seed, arm, meta, pin):
    m, efc = ARMS[arm]
    check(digest(order) == pin["order_sha"], "permutation")
    meta.update(order_sha=digest(order), M=m, efConstruction=efc, level_seed=seed,
                shuffle_seed=17120000+seed, batch=50000)
    h = faiss.IndexHNSWFlat(DIM, m, faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction = efc
    h.hnsw.rng = faiss.RandomGenerator(seed)
    for i in range(0, len(docs), 50000):
        h.add(docs[order[i:i+50000]])
        if h.ntotal % 250000 == 0:
            print("HNSW", seed, arm, h.ntotal, flush=True)
    levels = faiss.vector_to_array(h.hnsw.levels)
    check(digest(levels) == pin["level_sha"], "HNSW levels")
    meta.update(level_sha=digest(levels), graph_sha=digest(faiss.vector_to_array(h.hnsw.neighbors)))
    return h

def compact(h, path, full_size, tail_size):
    """Hash the complete serialized file but store only the non-vector prefix for HNSW."""
    temp = path.with_suffix(path.suffix + ".partial")
    sig, pos = hashlib.sha256(), 0
    keep = full_size - tail_size
    check(keep > 0, "layout")
    with temp.open("wb") as dst:
        def write(buf):
            nonlocal pos
            sig.update(buf)
            if pos < keep:
                dst.write(buf[:keep-pos])
            pos += len(buf)
            return len(buf)
        writer = faiss.PyCallbackIOWriter(write, 4 << 20)
        faiss.write_index(h, writer)
        del writer
    check(pos == full_size and temp.stat().st_size == keep, ("Faiss layout",pos,full_size))
    temp.replace(path)
    return sig.hexdigest()

def parts(out, meta, docs):
    tag = str(meta["seed"]) + "_" + meta["arm"]
    file = out / (tag + (".index" if meta["arm"] == "P" else ".head"))
    verify(file, meta["stored_sha"])
    with file.open("rb") as stream:
        yield from iter(lambda: stream.read(4 << 20), b"")
    if meta["arm"] != "P":
        order = load_order(out, meta["seed"])
        for i in range(0, len(docs), 8192):
            yield memoryview(docs[order[i:i+8192]]).cast("B")

def restore(out, meta, docs, dest=None):
    """Deserialize in RAM or stream a full standalone .index to a NEW file."""
    sig = hashlib.sha256()
    pos = 0
    if dest is None:
        data = np.empty(meta["bytes"], np.uint8)
        for block in parts(out, meta, docs):
            sig.update(block)
            data[pos:pos+len(block)] = np.frombuffer(block, np.uint8)
            pos += len(block)
        check(pos == len(data) and sig.hexdigest() == meta["sha"], "reassembled bytes")
        return faiss.deserialize_index(data)
    check(not dest.exists(), dest)
    check(shutil.disk_usage(dest.parent).free > meta["bytes"] + (256 << 20), "insufficient disk")
    tmp = dest.with_suffix(dest.suffix + ".partial")
    with tmp.open("xb") as f:
        for block in parts(out, meta, docs):
            sig.update(block)
            pos += f.write(block)
    check(pos == meta["bytes"] and sig.hexdigest() == meta["sha"], "standalone file")
    verify(tmp, meta["sha"])
    tmp.replace(dest)

def load_order(out, seed):
    path = out / f"{seed}_order.npy"
    verify(path, PINS["index"][str(seed)]["order"])
    return np.load(path, allow_pickle=False)

def recipe(out, seed, arm, docs, q):
    tag = f"{seed}_{arm}"
    pin = PINS["index"][str(seed)][arm]
    path = out / (tag + (".index" if arm == "P" else ".head"))
    receipt = out / (tag + ".json")
    threads = 6 if arm == "P" else 12
    faiss.omp_set_num_threads(threads)
    check(faiss.omp_get_max_threads() == threads, "Faiss threads")
    if receipt.exists():
        m = read(receipt)
        check(m["seed"] == seed and m["arm"] == arm and m["db"] == PINS["db"], "wrong build")
        return restore(out, m, docs), m
    tail = 0 if arm == "P" else docs.nbytes
    check(shutil.disk_usage(out).free > pin["bytes"] - tail + (256 << 20), "insufficient disk")
    m = dict(seed=seed, arm=arm, db=PINS["db"], threads=threads, faiss=faiss.__version__,
             numpy=np.__version__, python=platform.python_version(), platform=platform.platform())
    if arm != "P":
        order = np.random.default_rng(17120000 + seed).permutation(len(docs))
        save_array(out / f"{seed}_order.npy", order.astype(np.int32), PINS["index"][str(seed)]["order"])
    start = time.monotonic()
    h = train_pq(docs, seed, m, pin) if arm == "P" else train_graph(docs, order, seed, arm, m, pin)
    m.update(build_s=time.monotonic()-start, bytes=pin["bytes"], ntotal=int(h.ntotal))
    check(h.ntotal == COUNT and h.d == DIM and h.metric_type == faiss.METRIC_INNER_PRODUCT, "index")
    m["sha"] = compact(h, path, m["bytes"], tail)
    m.update(stored_bytes=path.stat().st_size, stored_sha=sha(path), archive_sha=pin["sha"],
             archive_identical=(m["sha"] == pin["sha"]))
    if arm == "P":
        h.nprobe = 48
    else:
        h.hnsw.efSearch = 128
    ids = h.search(q[:64], 5)[1]
    del h
    h = restore(out, m, docs)
    if arm == "P":
        h.nprobe = 48
    else:
        h.hnsw.efSearch = 128
    check(np.array_equal(ids, h.search(q[:64], 5)[1]) and ids.min() >= 0, "reload smoke")
    m["reload_queries"] = 64
    put(receipt, m)
    print("PASS build and reload", tag, "archive_identical", m["archive_identical"], round(m["build_s"],2), flush=True)
    return h, m

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("seed", type=int, choices=[11,23,37])
    ap.add_argument("arm", choices=list("PCDE"))
    ap.add_argument("--export", type=Path, help="Write a standard Faiss index, no overwrites")
    a = ap.parse_args()
    docs, q = arrays(a.out)
    if a.export:
        meta = read(a.out / f"{a.seed}_{a.arm}.json")
        check(meta["seed"] == a.seed and meta["arm"] == a.arm, "receipt")
        restore(a.out, meta, docs, a.export)
        print("PASS export", a.export, meta["sha"])
    else:
        recipe(a.out, a.seed, a.arm, docs, q)
