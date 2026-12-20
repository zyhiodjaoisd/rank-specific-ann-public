"""Archive a text-free snapshot for reproducing the paired analysis."""
from pathlib import Path
import zipfile,hashlib,json,sys,subprocess,os,tempfile
d=Path(__file__).resolve().parent;p=d.parent
def digest(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
files=[p/name for name in ['core.py','build_scan.py','expand_all.py','reference.py','structure.py','check_graph.py','protocol.md','config.json','input.json','inputs.lock.json','analysis.lock.json','fp32_ready.json','rows.json','gold.npy','posting_replay.py','finish_replication.py','results/operating_points.csv','results/matches.csv']]
files+=list(p.glob('paired_*.py'))
files+=[d/name for name in ['frozen.json','protocol.md','results.md','run.log','replay.log','initial.log','resume.log','offline.md','findings.txt','mechanism.txt']]
files+=list(d.glob('*.py'))+list((d/'tables').glob('*'))
for folder in [p/'seed11']+[d/f's{s}' for s in (11,23,37)]:
    files.extend(f for f in folder.iterdir() if f.suffix in ('.npz','.json'))
files=sorted(set(files))
assert all(f.is_file() for f in files)
index={f.relative_to(p).as_posix():digest(f) for f in files}
index['README.md']=digest(d/'offline.md')
z=d/'analysis.zip'
tmp=z.with_suffix('.stage.zip')
with zipfile.ZipFile(tmp,'w') as h:
    for f in files:
        h.write(f,f.relative_to(p).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix=='.npz' else zipfile.ZIP_DEFLATED)
    h.write(d/'offline.md','README.md')
    h.writestr('manifest.json',json.dumps(index,indent=2))
with zipfile.ZipFile(tmp) as h,tempfile.TemporaryDirectory(dir=d,prefix='offline_check_') as test:
    h.extractall(test)
    def job(*cmd):subprocess.run([sys.executable,'-B',*cmd],cwd=test,check=True)
    job('paired/integrity.py')
    job('paired/analyze.py')
    job('paired/cooccurrence.py')
    job('paired/report.py')
    for s in [11,23,37]:job('paired/verify.py',str(s))
    assert digest(d/'results.md')==digest(Path(test)/'paired/results.md')
    for f in (d/'tables').glob('*.csv'):
        assert digest(f)==digest(Path(test)/'paired/tables'/f.name),f.name
    print('PASS offline rebuild all CSVs')
tmp.replace(z)
z.with_suffix('.sha256').write_text(digest(z)+'  analysis.zip\n',encoding='ascii')
print(z.stat().st_size,digest(z))
