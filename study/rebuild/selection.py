"""Reconstruct the Hotpot holdout before encoding or retrieval. No stored holdout labels or IDs."""
import gzip, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import duckdb
from shared import HERE, PINS, check, norm, put, read, verify

def key(text):
    return hashlib.sha256(text.encode()).hexdigest()

def normalized_question(text):
    return key(re.sub(r"[\W_]+", "", text.casefold()))

def prepare(raw, out):
    for n in ("validation.parquet", "musique.jsonl", "hotpot_train0.parquet"):
        verify(raw / n, PINS["sources"][n]["sha256"])
    for n in ("development.json","exclusions.json"):
        verify(HERE / n, PINS[n])
    prior = read(HERE / "exclusions.json")
    order = read(HERE / "development.json")
    check(len(order) == 1558, "development")
    excluded = set(prior["earlier_train_ids"]) | {u for _,u in order}
    texts = set(prior["earlier_question_overlap"])
    used_ids, used_text = map(set, prior["intake"])
    def mark(uid, q):
        used_ids.add(key(uid))
        used_text.add(key(norm(q)))
        texts.add(normalized_question(q))
    with (raw / "musique.jsonl").open(encoding="utf8") as f:
        for q in map(json.loads, f):
            mark(q["id"], q["question"])
    for uid, q in duckdb.read_parquet(str(raw / "validation.parquet")).select("id,question").fetchall():
        mark(uid, q)
    docs = {}
    h = hashlib.sha256()
    with gzip.open(out / "passages.jsonl.gz", "rb") as f:
        for i, line in enumerate(f):
            h.update(line)
            if i < 368270:
                docs[json.loads(line)[2]] = i
    check(h.hexdigest() == PINS["logical_sha"] and len(docs) == 368270, "document map")
    blocked = set(prior["other_supports"])
    pool = []
    with duckdb.connect(config={"threads":3}) as db:
        cursor = db.execute("select id,question,type,supporting_facts,context from read_parquet(?) order by id",
                            [str(raw / "hotpot_train0.parquet")])
        while batch := cursor.fetchmany(256):
            for uid, q, kind, facts, ctx in batch:
                u, txt = key(uid), key(norm(q))
                eligible = u not in used_ids and txt not in used_text
                used_ids.add(u)
                used_text.add(txt)
                labels = set()
                if eligible:
                    by_title = defaultdict(list)
                    for title, sents in zip(ctx["title"],ctx["sentences"],strict=True):
                        body = norm(" ".join(sents))
                        if body:
                            by_title[title].append((docs[body],sents))
                    for title, j in zip(facts["title"],facts["sent_id"],strict=True):
                        candidates = by_title[title]
                        if len(candidates) != 1:
                            eligible = False
                            break
                        doc, sents = candidates[0]
                        if not 0 <= j < len(sents) or not sents[j].strip():
                            eligible = False
                            break
                        labels.add(key("doc/" + str(doc)))
                if u in excluded:
                    blocked.update(labels)
                if eligible and len(labels) == 2:
                    pool.append((key("hold8/main/"+uid), u, normalized_question(q), kind, labels))
    counts, kinds, seen = Counter(), Counter(), set()
    for _, u, qid, kind, labels in sorted(pool):
        if u in excluded:
            counts["prior_id"] += 1
        elif qid in texts:
            counts["duplicate_text"] += 1
        elif blocked & labels:
            counts["prior_support"] += 1
        elif seen & labels:
            counts["shared_support"] += 1
        else:
            kinds[kind] += 1
            seen.update(labels)
            texts.add(qid)
            order.append(["hotpot", u])
            if len(order) == 3558:
                break
    audit = dict(mapped=len(pool), prior_docs=len(blocked), screened=sum(counts.values())+len(order)-1558,
                 excluded_before_stop=dict(counts), selected=len(order)-1558, unique_supports=len(seen), types=dict(kinds))
    check(audit == PINS["selection"], audit)
    tmp = out / "splits.partial.json"
    put(tmp, order)
    verify(tmp, PINS["splits"])
    tmp.replace(out / "splits.json")
    put(out / "selection.json", audit)
    print("PASS resampled holdout", audit, flush=True)

if __name__ == "__main__":
    prepare(*[Path(v).resolve() for v in sys.argv[1:]])
