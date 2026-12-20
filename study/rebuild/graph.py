"""Reconstruct all directed title links, including unvisited documents."""
import gzip, hashlib, json, re, sys, time
from pathlib import Path
import duckdb, numpy as np
from shared import PINS, check, norm, put, save_array, verify

WORDS = re.compile(r"\w+")

def title_trie(raw, rows):
    mu, hot = {}, {}
    with (raw / "musique.jsonl").open(encoding="utf8") as f:
        for q in map(json.loads, f):
            for p in q["paragraphs"]:
                mu.setdefault(norm(p["paragraph_text"]), set()).add(p["title"])
    for ctx, in duckdb.read_parquet(str(raw / "validation.parquet")).select("context").fetchall():
        for title, lines in zip(ctx["title"], ctx["sentences"], strict=True):
            hot.setdefault(norm(" ".join(lines)), set()).add(title)
    trie = {}
    def register(title, i):
        words = WORDS.findall(title.lower())
        if words:
            node = trie
            for word in words:
                node = node.setdefault(word, {})
            node.setdefault(None, set()).add(i)
    h = hashlib.sha256()
    with gzip.open(rows, "rb") as f:
        for i, line in enumerate(f):
            h.update(line)
            j, title, text, *_ = json.loads(line)
            check(i == j, j)
            if i < 100000:
                for t in hot.get(text, ()):
                    register(t, i)
            elif title:
                register(title, i)
            for t in mu.get(text, ()):
                register(t, i)
    check(i == 999999 and h.hexdigest() == PINS["logical_sha"], "corpus")
    return trie

def links(i, text, trie):
    words, adj = WORDS.findall(text), set()
    for start in range(len(words)):
        node = trie
        for j in range(start, len(words)):
            node = node.get(words[j])
            if not node:
                break
            if None in node:
                adj.update(node[None])
    adj.discard(i)
    return sorted(adj)

def build(raw, out):
    t = time.monotonic()
    for n in ("validation.parquet", "musique.jsonl"):
        verify(raw / n, PINS["sources"][n]["sha256"])
    rows = out / "passages.jsonl.gz"
    trie = title_trie(raw, rows)
    counts = np.zeros(1000001, dtype="<i8")
    tmp = out / "neighbors.partial"
    with tmp.open("wb") as f, gzip.open(rows, "rb") as stream:
        for i, line in enumerate(stream):
            adj = links(i, json.loads(line)[2], trie)
            counts[i+1] = counts[i] + len(adj)
            f.write(np.asarray(adj, dtype="<i4").tobytes())
            if (i+1) % 100000 == 0:
                print("CSR", i+1, counts[i+1], flush=True)
    verify(tmp, PINS["graph"]["neighbors.i32"])
    save_array(out / "offsets.npy", counts, PINS["graph"]["offsets.npy"])
    tmp.replace(out / "neighbors.i32")
    put(out / "graph.json", dict(hashes=PINS["graph"], edges=int(counts[-1]), seconds=time.monotonic()-t))
    print("PASS graph", counts[-1])

if __name__ == "__main__":
    build(*[Path(v).resolve() for v in sys.argv[1:]])
