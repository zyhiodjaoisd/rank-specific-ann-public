from pathlib import Path
import hashlib,subprocess,sys,tempfile
p=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Do not use -O")
for line in (p/'SHA256SUMS').read_text().splitlines():
    h,n=line.split("  ")
    assert h==hashlib.sha256((p/n).read_bytes()).hexdigest(),n
with tempfile.TemporaryDirectory(dir=p) as d:
    subprocess.run([sys.executable,'-B',str(p/'summarize.py'),d],check=True)
    files=list(Path(d).glob('*.csv'));assert len(files)==9
    for f in files:assert f.read_bytes()==(p/'results'/f.name).read_bytes(),f.name
print('PASS manifest and 9 byte-identical aggregate CSVs',flush=True)
subprocess.run([sys.executable,'-B',str(p/'verify.py')],check=True)

