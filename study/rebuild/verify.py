"""Check reconstructed artifacts and compare them with protocol fingerprints after search."""
import argparse, csv, gzip, hashlib, io
from pathlib import Path
import numpy as np
from shared import HERE, PINS, check, put, read, sha, verify
from evaluate import POOLS, metrics
from indexes import arrays, digest, parts

def prepare(out):
    for n in ("development.json", "exclusions.json", "comparison.json"):
        verify(HERE / n, PINS[n])
    meta = read(out / "corpus.json")
    check(meta["raw"] == {n:v["sha256"] for n,v in PINS["sources"].items()}, "source manifest")
    check(meta["counts"] == {"original":100000, "hotpot_context":268270, "wiki_20231101":631730}, "counts")
    check(meta["articles"] == 86248, "articles")
    h = hashlib.sha256()
    with gzip.open(out / "passages.jsonl.gz", "rb") as f:
        for block in iter(lambda:f.read(4<<20), b""):
            h.update(block)
    check(h.hexdigest() == PINS["logical_sha"], "passages")
    for n, v in PINS["blocks"].items():
        verify(out / "tokens" / n, v["input"])
    check(read(out / "selection.json") == PINS["selection"], "sample")
    verify(out / "splits.json", PINS["splits"])
    for n, v in PINS["inputs"].items():
        verify((out / "tokens" if n == "queries.npy" else out) / n,v)
    for n, v in PINS["graph"].items():
        verify(out / n,v)
    return dict(inputs=len(meta["raw"]), passages=sum(meta["counts"].values()), tokens=len(PINS["blocks"]),
                queries=len(read(out / "splits.json")), holdout=PINS["selection"]["selected"],
                edges=(out / "neighbors.i32").stat().st_size//4)

def vectors(out):
    verify(out / "weights.npz", PINS["weight"])
    docs, q = arrays(out)
    progress = read(out / "progress.json")
    for name, ref in PINS["blocks"].items():
        start = int(name.split(".")[0])
        buf = io.BytesIO()
        np.save(buf, docs[start:start+10000], allow_pickle=False)
        sig = hashlib.sha256(buf.getbuffer()).hexdigest()
        check(sig == ref["output"] == progress["blocks"][name]["sha256"], name)
    return docs

def compare(out, seed, arm, docs, exact, gold, ref):
    tag = f"{seed}_{arm}"
    build = read(out / (tag + ".json"))
    pin = PINS["index"][str(seed)][arm]
    check(build["seed"] == seed and build["arm"] == arm and build["db"] == PINS["db"], tag)
    check(build["ntotal"] == 1000000 and build["reload_queries"] == 64, tag)
    for k in (["train_sha"] if arm == "P" else ["order_sha","level_sha"]):
        check(build[k] == pin[k], (tag,k))
    h = hashlib.sha256()
    total = 0
    for piece in parts(out, build, docs):
        h.update(piece)
        total += len(piece)
    check(total == build["bytes"] == pin["bytes"] and h.hexdigest() == build["sha"], tag)
    same = h.hexdigest() == pin["sha"]
    check(same == build["archive_identical"], tag)
    meta = read(out / f"{tag}_eval.json")
    check(meta["index"] == h.hexdigest() and set(meta["fields"]) == set(ref), tag)
    verify(out / f"{tag}_eval.npz", meta["trace"])
    verify(out / f"{tag}.csv", meta["csv"])
    with (out / f"{tag}.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == len(ref)*len(POOLS), tag)
    delta, matched = [], 0
    with np.load(out / f"{tag}_eval.npz", allow_pickle=False) as z:
        for setting, target in ref.items():
            a = {n:z[setting+"_"+n] for n in ("ids","direct","paths","fix")}
            hashes = {n:digest(v) for n,v in a.items()}
            check(hashes == meta["fields"][setting], setting)
            check(np.all((a["fix"] == exact[:,0,None]).any(1)), "restore")
            check(all(v.min() >= (-1 if k=="paths" else 0) and v.max() < len(docs)
                      for k,v in a.items()), "trace ID")
            matches = {n:v == target["digests"][n] for n,v in hashes.items()}
            matched += int(all(matches.values()))
            counts = metrics(a["ids"], a["direct"], a["paths"], exact, gold)
            for pool, sl in POOLS.items():
                row, = [r for r in rows if r["pool"] == pool and r["setting"] == setting]
                check(row["seed"] == str(seed) and row["arm"] == arm and
                      int(row["n"]) == sl.stop - sl.start, (tag, pool, "pool metadata"))
                for name, vector in counts.items():
                    check(int(row[name]) == vector[sl].sum(), (tag, setting, name))
                check(float(row["r5"]) == round(int(row["correct5"])*20/int(row["n"]),6), "recall")
                result = dict(seed=seed,arm=arm,setting=setting,pool=pool,n=int(row["n"]),
                              index_equal=same, **{n+"_equal":v for n,v in matches.items()})
                for name, before in target[pool].items():
                    result[name] = int(row[name])
                    result[name+"_archive"] = before
                    result[name+"_delta"] = int(row[name])-before
                delta.append(result)
    rec = dict(sha256=build["sha"], archive_sha256=pin["sha"], archive_identical=same,
               ntotal=build["ntotal"], reload_queries=build["reload_queries"],
               build_s=build["build_s"], settings=len(ref), matching_settings=matched,
               stored_bytes=build["stored_bytes"], bytes=total,
               max_abs_holdout_delta={k:max(abs(r[k+"_delta"]) for r in delta if r["pool"]=="holdout")
                                      for k in ("correct5","gold1","complete","restored")})
    return rec, delta

def differs(record, rows):
    return (not record["archive_identical"] or record["matching_settings"] != record["settings"]
            or any(value != 0 for row in rows for key,value in row.items() if key.endswith("_delta")))


def verify_all(out, seeds, arms, report_dir=None, require_identical=False):
    report_dir = (report_dir or out).resolve()
    check(not report_dir.is_relative_to(HERE), "Keep reports outside the source tree")
    check(len(set(seeds)) == len(seeds) and len(set(arms)) == len(arms), "duplicate options")
    status = prepare(out)
    docs = vectors(out)
    verify(out / "exact.npy", PINS["exact5"])
    meta = read(out / "exact.json")
    verify(out / "fp32_exact.npz", meta["sha"])
    with np.load(out / "fp32_exact.npz",allow_pickle=False) as e:
        exact = e["ids"]
        check(digest(exact) == PINS["exact_ids"], "exact")
        scores_equal = digest(e["scores"]) == PINS["exact_scores"]
        check(scores_equal == meta["scores_identical"], "exact scores")
    check(np.array_equal(exact[np.r_[0:358,1558:3558],:5],np.load(out / "exact.npy")), "service reference")
    status.update(vectors=PINS["db"], query_vectors=PINS["queries"], exact_ids=True,
                  exact_scores=scores_equal, exact_file=meta["sha"] == PINS["exact"], indexes={})
    gold = np.load(out / "gold.npy",allow_pickle=False)
    reference = read(HERE / "comparison.json")
    rows, pq_drift, graph_drift = [], [], []
    for seed in seeds:
        for arm in arms:
            tag = f"{seed}_{arm}"
            rec, delta = compare(out,seed,arm,docs,exact,gold,reference[tag])
            status["indexes"][tag] = rec
            rows.extend(delta)
            if differs(rec, delta):
                (pq_drift if arm == "P" else graph_drift).append(tag)
    report_dir.mkdir(parents=True,exist_ok=True)
    report = report_dir / "comparison.csv"
    with report.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    identical = bool(status["exact_file"] and scores_equal and not pq_drift and not graph_drift)
    status.update(aggregate_rows=len(rows), pq_drift=pq_drift, graph_drift=graph_drift,
                  identical=identical, comparison_sha=sha(report),
                  source_sha={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py",".json")})
    put(report_dir / "verification.json",status)
    check(not pq_drift, ("PQ drift",pq_drift))
    if require_identical:
        check(identical, "Rebuilt files or decisions differ from the archive. See verification.json.")
    check(scores_equal, "Different numerical stack changed float64 scores")
    print("PASS verification",list(status["indexes"]),len(rows),"rows. Archive identity:",identical)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--report-dir",type=Path,help="Separate report destination")
    ap.add_argument("--seeds",nargs="+",type=int,choices=[11,23,37],default=[11])
    ap.add_argument("--arms",nargs="+",choices=list("PCDE"),default=list("PCDE"))
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--require-identical", action="store_true",
                       help="Also fail on HNSW byte, trace, aggregate or exact archive drift")
    a = ap.parse_args()
    if a.prepare_only:
        print("PASS preparation",prepare(a.out))
    else:
        verify_all(a.out,a.seeds,a.arms,a.report_dir,a.require_identical)
