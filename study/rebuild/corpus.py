"""Build text and every token block from the pinned raw shards, in document-ID order."""
import gzip, hashlib, json, os, sys, time
from collections import Counter
from pathlib import Path
os.environ.setdefault("RAYON_NUM_THREADS", "6")
import duckdb, numpy as np, tokenizers
from shared import PINS, check, norm, put, save_array, validate_raw, verify

def tokenizer(raw):
    tok = tokenizers.Tokenizer.from_file(str(raw / "tokenizer.json"))
    tok.enable_truncation(max_length=256)
    tok.no_padding()
    return tok

def tokenize(tok, texts):
    a = np.zeros((len(texts), 256), np.uint16)
    for i, item in enumerate(tok.encode_batch(texts)):
        a[i, :len(item.ids)] = item.ids
    return a

def stream(db, raw):
    docs = set()
    for ctx, in db.execute("select context from read_parquet(?)", [str(raw / "validation.parquet")]).fetchall():
        docs.update(norm(" ".join(s)) for s in ctx["sentences"])
    with (raw / "musique.jsonl").open(encoding="utf8") as f:
        for q in map(json.loads, f):
            docs.update(norm(p["paragraph_text"]) for p in q["paragraphs"])
    for text, in db.execute("select distinct context from read_parquet(?)", [str(raw / "squad.parquet")]).fetchall():
        docs.add(norm(text))
    ordered = sorted(docs)
    np.random.default_rng(42).shuffle(ordered)
    seen = set(ordered[:100000])
    check(len(seen) == 100000 and "" not in seen, "initial corpus")
    for i, text in enumerate(ordered[:100000]):
        yield [i, None, text, "original", None, None]
    del ordered, docs
    cursor = db.execute("select context from read_parquet(?) order by id", [str(raw / "hotpot_train0.parquet")])
    while batch := cursor.fetchmany(256):
        for ctx, in batch:
            for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True):
                text = norm(" ".join(sentences))
                if text and text not in seen:
                    yield [len(seen), title, text, "hotpot_context", None, None]
                    seen.add(text)
    check(len(seen) == 368270, len(seen))
    cursor = db.execute("select id,title,text from read_parquet(?) order by md5(id),id", [str(raw / "wiki_source/wiki.parquet")])
    while batch := cursor.fetchmany(100):
        for article, title, body in batch:
            for j, para in enumerate(body.splitlines()):
                if 35 <= len(para.split()) <= 250:
                    text = norm(para)
                    if text and text not in seen:
                        yield [len(seen), title, text, "wiki_20231101", article, j]
                        seen.add(text)
                        if len(seen) == 1000000:
                            return
    raise ValueError("Source exhausted")

def build(raw, out):
    started = time.monotonic()
    hashes = validate_raw(raw)
    print("Verified", len(hashes), "raw files", flush=True)
    tokens = out / "tokens"
    tokens.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(raw)
    digest, counts, articles, chunk = hashlib.sha256(), Counter(), set(), []
    tmp = out / "passages.partial.gz"
    settings = {"threads": 3, "memory_limit": "3GB", "temp_directory": str(out / "scratch")}
    with duckdb.connect(config=settings) as db, gzip.open(tmp, "wb", compresslevel=3) as f:
        for i, row in enumerate(stream(db, raw)):
            check(row[0] == i, i)
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            f.write(line)
            digest.update(line)
            counts[row[3]] += 1
            if row[4] is not None:
                articles.add(row[4])
            chunk.append(row[2])
            if len(chunk) == 10000:
                dest = tokens / f"{i-9999}.npy"
                expected = PINS["blocks"][dest.name]["input"]
                if dest.exists():
                    verify(dest, expected)
                else:
                    save_array(dest, tokenize(tok, chunk), expected)
                chunk.clear()
                print("tokens", i+1, round(time.monotonic()-started, 2), flush=True)
    check(not chunk and i == 999999 and len(articles) == 86248, (i, len(articles)))
    check(digest.hexdigest() == PINS["logical_sha"], digest.hexdigest())
    tmp.replace(out / "passages.jsonl.gz")
    put(out / "corpus.json", dict(raw=hashes, logical_sha=digest.hexdigest(), counts=counts,
        articles=len(articles), tokens=100, duckdb=duckdb.__version__, numpy=np.__version__,
        tokenizers=tokenizers.__version__, seconds=time.monotonic()-started))
    print("PASS", counts, digest.hexdigest())

if __name__ == "__main__":
    build(*[Path(v).resolve() for v in sys.argv[1:]])
