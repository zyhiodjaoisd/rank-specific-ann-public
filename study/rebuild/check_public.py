"""Test each public provider in a temporary directory. Save only verification records."""
import sys, tempfile, time
from pathlib import Path
from fetch import acquire
from shared import PINS, put, read
dest = Path(sys.argv[1]).resolve()
dest.mkdir(parents=True,exist_ok=True)
log = dest / "checked.json"
result = read(log) if log.exists() else {}
for name in ["tokenizer.json","musique.jsonl","squad.parquet","validation.parquet","bge.onnx","hotpot_train0.parquet","wiki_source/wiki.parquet"]:
    if result.get(name,{}).get("sha256") == PINS["sources"][name]["sha256"]:
        continue
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            root = Path(temp)
            sha = acquire(root,name,True)
            result[name] = dict(sha256=sha,bytes=(root/name).stat().st_size)
    except Exception as error:
        result[name] = dict(error=type(error).__name__, reason=str(error).split("?")[0][:150])
    result[name]["seconds"] = round(time.monotonic()-start,2)
    put(log,result)
    print(name,result[name],flush=True)
sys.exit(0 if all("sha256" in result[n] for n in PINS["sources"]) else 1)
