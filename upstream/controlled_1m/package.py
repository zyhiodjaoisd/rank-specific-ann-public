from core import *
import zipfile,subprocess
check()
assert read(p/'status.json')['stage']=='seed11_complete'
for n,h in read(p/'analysis.lock.json').items():assert sha(p/n)==h,n
for name in list('ABCDE')+['fp32_pq','mixed_pq']:
    assert read(out/(name+'.json'))['sha']==sha(out/(name+'.index'))
files=[]
for pattern in ['*.py','*.md','*.ps1','*.json','*.log','*.err','gold.npy','seed11/*.npz','seed11/*.json','results/*.csv','results/*.md','wiki/report.json','wiki/ties.npz','wiki/complete.json']:
    files.extend(p.glob(pattern))
assert len(files)==len(set(files))
checks=''.join(sha(f)+'  '+f.relative_to(p).as_posix()+'\n' for f in sorted(files))
src=p/'seed11-replay.zip'
with zipfile.ZipFile(src,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for f in sorted(files):
        z.write(f,f.relative_to(p).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix=='.npz' else zipfile.ZIP_DEFLATED)
    z.writestr('SHA256SUMS',checks)
tmp=p/'archive_test'
tmp.mkdir(exist_ok=False)
with zipfile.ZipFile(src) as z:
    assert z.testzip() is None
    z.extractall(tmp)
subprocess.run([sys.executable,'-B',str(tmp/'replay.py')],check=True)
subprocess.run([sys.executable,'-B',str(tmp/'tables.py')],check=True)
for n in ['positions.py','target_drift.py']:
    subprocess.run([sys.executable,'-B',str(tmp/n)],check=True)
for name in ('same_targets.csv','seed11.md','positions.csv','target_drift.csv'):assert sha(tmp/'results'/name)==sha(p/'results'/name)
print(len(files),'files',src.stat().st_size,'bytes',sha(src))
(p/'archive.sha256').write_text(sha(src)+'  '+src.name+'\n')

