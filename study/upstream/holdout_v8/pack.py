from pathlib import Path
import zipfile,hashlib
p=Path(__file__).resolve().parent
files=["report.md","README.md","protocol.md","lock.sha256","rule.py","select_encode.py","external.py","measure.py","score.py","complement.py","verify.py","audit.json","sample.sha256.json","measure.log","external.log","select.log"]
for tag in ["main","external"]:
    files.extend(tag+s for s in ["_run.npz","_q.npy","_environment.json","_sample.json"])
files+=[f.name for f in sorted(p.glob("*.csv"))]
def sha(f):return hashlib.sha256((p/f).read_bytes()).hexdigest()
(p/"SHA256SUMS").write_text("".join(sha(f)+"  "+f+"\n" for f in files))
name="holdout-v8-offline.zip"
with zipfile.ZipFile(p/name,"w",zipfile.ZIP_DEFLATED) as z:
    for f in files+["SHA256SUMS"]:z.write(p/f,"holdout_v8/"+f)
(p/"archive.sha256").write_text(sha(name)+"  "+name+"\n")
print(len(files)+1,"files",(p/name).stat().st_size,sha(name))
