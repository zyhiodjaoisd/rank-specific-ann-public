"""Check the publication snapshot and compare matched cells across two aggregate extracts."""
import csv
import hashlib
import io
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def need(condition, message):
    if not condition:
        raise ValueError(message)

def inventory():
    def lines(name):
        items = [row.split("  ", 1) for row in (ROOT/name).read_text("ascii").splitlines()]
        entries = {k:v for v, k in items}
        need(len(entries) == len(items), "duplicate file names")
        return entries
    pins = lines("SOURCE.sha256")
    scripts = lines("CODE.sha256")
    files = {}
    for f in ROOT.rglob("*"):
        rel = f.relative_to(ROOT)
        if rel.parts[0] == ".git":
            continue
        need(not f.is_symlink() and f.resolve().is_relative_to(ROOT), "external path")
        if f.is_file() and rel.as_posix() != "SOURCE.sha256":
            files[rel.as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    need(files == pins, "unexpected, changed or missing files. Use a fresh copy and python -B")
    need({k:v for k,v in files.items() if k.endswith((".py",".sh"))} == scripts, "code inventory")
    tables = {k:v for k,v in files.items() if k.endswith(".csv")}
    count = 0
    for name in tables:
        rows = csv.reader(io.StringIO((ROOT/name).read_text("utf-8-sig")), strict=True)
        cols = next(rows)
        need(len(set(cols)) == len(cols), name)
        for row in rows:
            need(len(row) == len(cols), name)
            count += 1
    need((len(tables), count) == (46, 15357), "table inventory")
    print("PASS", len(scripts), "programs,", len(tables), "tables,", count, "aggregate rows", flush=True)

def read(name):
    with (ROOT/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    inventory()
    subprocess.run([sys.executable, "-I", "-B", "-S", str(ROOT/"reproduce.py"), "quick"], check=True)
    points = read("tables/operating_points.csv")
    pairs = [p for p in read("checks/pairs.csv") if
             (p["arm"],p["basis"],p["pool"]) == ("E","high","holdout")]
    hits, full, unique = [0,0], [0,0], [0,0]
    for pair in pairs:
        for i,(method,arm) in enumerate([("H","E"),("P","fp32")]):
            r, = [row for row in points if (row["seed"],row["arm"],row["pool"],row["setting"])
                  == (pair["seed"],arm,"holdout",pair[method])]
            need(int(r["n"]) == 2000, "query count")
            need(abs(int(r["correct5"])/100-float(pair[method+"_R5"])) < 1e-6, "recall")
            for key, suffix in [("complete","_full"),("gold1","_first"),("restored","_fix")]:
                need(r[key] == pair[method+suffix], key)
            hits[i] += int(r["correct5"])
            full[i] += int(r["complete"])
            unique[i] += int(pair[method+"_only"])
    need(hits == [29479,29400] and full == [4402,4486] and unique == [54,138], "total")
    for i,name in enumerate(["HNSW E256","Refined IVF-PQ P128x400"]):
        print(f"{name}  Recall@5 {hits[i]}/30000 ({hits[i]/300:.2f}%)  "
              f"Complete {full[i]}/6000 ({full[i]/60:.2f}%)  Exclusive {unique[i]}")
    print("PASS 2,000 questions reused in 3 builds. The denominators count repeated observations.")
if __name__ == "__main__":
    main()
