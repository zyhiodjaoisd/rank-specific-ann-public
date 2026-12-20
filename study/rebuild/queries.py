"""Resolve fixed query fingerprints without importing historical labels, embeddings or answers."""
import gzip, hashlib, json, re, sys
from pathlib import Path
import duckdb, numpy as np
from corpus import tokenizer, tokenize
from shared import PINS, check, norm, put, read, save_array, verify

def key(text):
    return hashlib.sha256(text.encode()).hexdigest()

def collect(raw, order):
    wanted = {u: d for d,u in order}
    questions = {}
    with (raw / "musique.jsonl").open(encoding="utf8") as f:
        for q in map(json.loads, f):
            uid = key(q["id"])
            if wanted.get(uid) != "musique":
                continue
            bodies = [norm(p["paragraph_text"]) for p in q["paragraphs"] if p["is_supporting"]]
            check(uid not in questions, uid)
            questions[uid] = q["question"], bodies
    with duckdb.connect(config={"threads": 3}) as con:
        cursor = con.execute("select id,question,supporting_facts,context from read_parquet(?)",
                             [str(raw / "hotpot_train0.parquet")])
        while batch := cursor.fetchmany(256):
            for raw_id, text, facts, ctx in batch:
                uid = key(raw_id)
                if wanted.get(uid) not in ("hotpot", "fresh"):
                    continue
                bodies = []
                for title, j in zip(facts["title"], facts["sent_id"], strict=True):
                    check(ctx["title"].count(title) == 1, uid)
                    sentences = ctx["sentences"][ctx["title"].index(title)]
                    check(0 <= j < len(sentences) and sentences[j].strip(), uid)
                    bodies.append(norm(" ".join(sentences)))
                check(uid not in questions, uid)
                questions[uid] = text, bodies
    check(len(questions) == len(wanted) == len(order) == 3558, len(questions))
    return questions

def build(raw, out):
    for n in ("hotpot_train0.parquet", "musique.jsonl", "tokenizer.json"):
        verify(raw / n, PINS["sources"][n]["sha256"])
    verify(out / "splits.json", PINS["splits"])
    order = read(out / "splits.json")
    questions = collect(raw, order)
    wanted = {s for _, bodies in questions.values() for s in bodies}
    lookup = {}
    digest = hashlib.sha256()
    with gzip.open(out / "passages.jsonl.gz", "rb") as f:
        for i, line in enumerate(f):
            digest.update(line)
            row = json.loads(line)
            if row[2] in wanted:
                lookup[row[2]] = i
    check(digest.hexdigest() == PINS["logical_sha"], "corpus")
    check(len(lookup) == len(wanted), (len(lookup), len(wanted)))
    rows, texts = [], []
    gold = np.full((3558,15), -1, np.int64)
    for i, (d,u) in enumerate(order):
        text, bodies = questions[u]
        rows.append([d, u, key(re.sub(r"[\W_]+", "", text.casefold()))])
        texts.append("Represent this sentence for searching relevant passages: " + text)
        ids = sorted({lookup[s] for s in bodies})
        check(2 <= len(ids) <= 15, (i, ids))
        gold[i,:len(ids)] = ids
    check(len({row[2] for row in rows}) == 3558, "duplicate question")
    check((set(gold[:358].ravel()) & set(gold[1558:].ravel())) <= {-1}, "support overlap")
    tmp = out / "rows.partial.json"
    tmp.write_bytes(json.dumps(rows, indent=2).replace("\n", "\r\n").encode())
    verify(tmp, PINS["inputs"]["rows.json"])
    tmp.replace(out / "rows.json")
    save_array(out / "tokens/queries.npy", tokenize(tokenizer(raw), texts), PINS["inputs"]["queries.npy"])
    save_array(out / "gold.npy", gold, PINS["inputs"]["gold.npy"])
    put(out / "queries.json", dict(order=PINS["splits"], hashes=PINS["inputs"],
        splits=[358,800,400,2000], unique_supports=len(lookup), annotations=int((gold >= 0).sum())))
    print("PASS queries, evidence IDs and tokens", len(texts), len(lookup), flush=True)

if __name__ == "__main__":
    build(*[Path(v).resolve() for v in sys.argv[1:]])
