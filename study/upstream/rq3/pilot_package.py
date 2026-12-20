from pathlib import Path
import zipfile,hashlib,sys,subprocess,tempfile
r=Path(__file__).resolve().parent
def sha(x):
    with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=list(k for k in (r/'pilot').rglob('*') if k.is_file())
files+=[r/k for k in ('PILOT.md','menu.json','protocol_rq3.md','path_expand.py','analyze.py','bench.py','figures.py','report.py','verify.py','manifest.json','citation_audit.md','citation_source.sha256','local.log','report.log')]
files+=[r/'data'/k for k in ('11_reference.npz','23_reference.npz','37_reference.npz','build.json','exact.npy','gold.npy','fp32_q.npy')]
z=r/'rq3-pilot.zip'
with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as a:
    for f in sorted(files):a.write(f,f.relative_to(r).as_posix())
with zipfile.ZipFile(z) as a,tempfile.TemporaryDirectory(dir=r/'temp') as base:
    a.extractall(base)
    for f in files:assert sha(Path(base)/f.relative_to(r))==sha(f)
    subprocess.run([sys.executable,'-B','analyze.py','pilot'],cwd=base,check=True)
    import csv
    def table(f):
        with f.open(encoding='utf8',newline='') as a:
            rows=csv.reader(a)
            return next(rows),sorted(rows)
    for f in (r/'pilot/summary').glob('*.csv'):
        new=Path(base)/f.relative_to(r)
        if sha(new)!=sha(f):
            x,y=table(f);u,v=table(new)
            if x!=u or y!=v:
                print('mismatch',f.name,len(y),len(v),[(x[j],a,b) for old,newrow in zip(y,v) if old!=newrow for j,(a,b) in enumerate(zip(old,newrow)) if a!=b][:5])
                raise ValueError(f)
            print(f.name,'identical cells with different row ordering')
        else:print(f.name,'identical bytes')
print('PASS WSL vs Windows CSV',len(files),z.stat().st_size,sha(z))
z.with_suffix('.zip.sha256').write_bytes((sha(z)+'  '+z.name+'\n').encode())
