"""Evaluate the freshly reloaded Faiss build, with separate k=5 and k=15 searches."""
import os, sys
# The archived PQ trainer and exact reference set this BEFORE loading NumPy or Faiss.
if __name__ == "__main__" and len(sys.argv) >= 4:
    os.environ["OPENBLAS_NUM_THREADS"] = "6" if sys.argv[3] == "P" else "1"
import argparse, csv
from pathlib import Path
import numpy as np
from shared import HERE, PINS, check, put, read, sha, verify
from indexes import arrays, digest, load_order, recipe
from path_expand import expand

PQ = [(24,100),(48,100),(64,200),(128,400)]
EF = [128,256,512,1024,2048]
LOW = [16,24,32,48,64,96]
POOLS = {"cal": slice(0,358), "original": slice(358,1158),
         "additional": slice(1158,1558), "holdout": slice(1558,3558)}

class Graph:
    def __init__(self, out):
        for name, expected in PINS["graph"].items():
            verify(out / name, expected)
        self.offsets = np.load(out / "offsets.npy", mmap_mode="r")
        self.neighbors = np.memmap(out / "neighbors.i32", dtype="<i4", mode="r")
        check(len(self.offsets) == 1000001 and self.offsets[-1] == len(self.neighbors), "CSR")

    def __getitem__(self, key):
        return self.neighbors[self.offsets[key]:self.offsets[key+1]].astype(np.int64)

def search(h, arm, order, docs, q):
    if arm == "P":
        for nprobe, k in PQ:
            h.nprobe = nprobe
            candidates = h.search(q, k)[1]
            check(candidates.min() >= 0, "PQ returned empty ID")
            direct = np.stack([b[np.argsort(-(docs[b] @ v))[:15]]
                               for b,v in zip(candidates, q, strict=True)]).astype(np.int32)
            yield f"P{nprobe}x{k}", direct[:,:5].copy(), direct
    else:
        for ef in (LOW if arm == "E" else []) + EF:
            h.hnsw.efSearch = ef
            raw = h.search(q, 15)[1]
            five = h.search(q, 5)[1]
            check(raw.min() >= 0 and five.min() >= 0, "HNSW returned empty ID")
            yield f"H{ef}", order[five], order[raw]

def two_hop(ids, q, graph, docs, first):
    fix = ids.copy()
    paths = np.full((2,len(q),15), -1, np.int32)
    for i,(r,v) in enumerate(zip(ids,q,strict=True)):
        orig = expand(r, v, 2, graph, docs)[0][:15]
        paths[0,i,:len(orig)] = orig
        if first[i] in r:
            paths[1,i] = paths[0,i]
        else:
            fix[i,0] = first[i]
            fix[i,1:] = r[np.argsort(-(docs[r] @ v), kind="stable")[:4]]
            fixed = expand(fix[i], v, 2, graph, docs)[0][:15]
            paths[1,i,:len(fixed)] = fixed
    return fix, paths

def complete(a, gold):
    return ((gold < 0) | (a[:,:,None] == gold[:,None,:]).any(1)).all(1)

def metrics(ids, direct, paths, exact, gold):
    match = (ids[:,:,None] == exact[:,None,:5]).any(1)
    labeled = (gold[:,:,None] == exact[:,None,:5]).any(1)
    before, after = [complete(a,gold) for a in paths]
    return dict(correct5=match.sum(1), r1_in5=match[:,0], eligible1=labeled[:,0],
                gold1=(match & labeled)[:,0], gold5=(match & labeled).sum(1),
                direct15=complete(direct,gold), complete=before, restored=after,
                restore_gain=after & ~before, restore_loss=before & ~after,
                prefix_diff=(ids != direct[:,:5]).any(1))

def assess(out, seed, arm, tag, h, meta, docs, q):
    graph = Graph(out)
    verify(out / "gold.npy", PINS["inputs"]["gold.npy"])
    gold = np.load(out / "gold.npy", allow_pickle=False)
    with np.load(out / "fp32_exact.npz", allow_pickle=False) as f:
        exact = f["ids"]
    check(digest(exact) == PINS["exact_ids"], "exact IDs")
    order = None if arm == "P" else load_order(out, seed)
    rows, traces, record = [], {}, {}
    for setting, ids, direct in search(h,arm,order,docs,q):
        check(ids.shape == (3558,5) and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0), setting)
        fix, paths = two_hop(ids, q, graph, docs, exact[:,0])
        measures = metrics(ids, direct, paths, exact, gold)
        for pool, ix in POOLS.items():
            counts = {key:int(values[ix].sum()) for key,values in measures.items()}
            n = len(ids[ix])
            rows.append(dict(seed=seed,arm=arm,setting=setting,pool=pool,n=n,
                             r5=round(counts["correct5"]*20/n,6), **counts))
        fields = dict(ids=ids, direct=direct, paths=paths, fix=fix)
        record[setting] = {key:digest(v) for key,v in fields.items()}
        traces.update({setting+"_"+k:v for k,v in fields.items()})
        print(tag, setting, "holdout", rows[-1]["r5"], rows[-1]["gold1"], rows[-1]["complete"], flush=True)
    trace = out / f"{tag}_eval.npz"
    table = out / f"{tag}.csv"
    np.savez_compressed(trace, **traces)
    with table.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    put(out / (tag + "_eval.json"), dict(index=meta["sha"], trace=sha(trace), csv=sha(table), fields=record))

def run(out, seed, arm):
    tag = f"{seed}_{arm}"
    docs, q = arrays(out)
    h, meta = recipe(out, seed, arm, docs, q)
    assess(out, seed, arm, tag, h, meta, docs, q)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("seed", type=int, choices=[11,23,37])
    ap.add_argument("arm", choices=list("PCDE"))
    a = ap.parse_args()
    run(a.out, a.seed, a.arm)
