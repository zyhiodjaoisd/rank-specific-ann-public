"""Offline audit of the three generations of evidence. Python 3.14 and numpy."""
import argparse, hashlib, json, shutil, subprocess, sys, zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[1]
A=R/'assets'
W=R/'work'
files={'paired':'controlled_1m/paired/analysis.zip','diagnostic':'paper_focus/index_audit/diagnostic.zip',
       'reader':'revision_eab_v6/PVLDB-EAB-artifact-v6.zip','tools':'controlled_1m/rq3/rq3-tools.zip',
       'pilot':'controlled_1m/rq3/rq3-validation.zip','server':'controlled_1m/rq3/rq3-server.tar'}
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def stage(root):
    A.mkdir(exist_ok=True)
    info={}
    for k,v in files.items():
        p=root/v
        h=sha(p) if k!='server' else p.with_suffix('.tar.sha256').read_text().split()[0]
        info[k]=dict(name=p.name,bytes=p.stat().st_size,sha256=h)
        if k!='server':shutil.copyfile(p,A/p.name)
    (R/'assets.json').write_text(json.dumps(info,indent=2)+'\n')
    (R/'rq3-server.tar.sha256').write_text(info['server']['sha256']+'  rq3-server.tar\n')
def unpack(k,x):
    p=A/x['name']
    if p.stat().st_size!=x['bytes'] or sha(p)!=x['sha256']: raise ValueError(p)
    if k in ('server','tools'):return
    dest=W/k
    with zipfile.ZipFile(p) as z:
        for fn in z.namelist():
            if not (dest/fn).resolve().is_relative_to(dest.resolve()):raise ValueError(fn)
        z.extractall(dest)
def run(k,*args):
    print(k,*args,flush=True)
    subprocess.run([sys.executable,'-B',*args],cwd=W/k,check=True)
def replay():
    run('paired','paired/integrity.py')
    for script in ['analyze','cooccurrence']:run('paired','paired/'+script+'.py')
    for i in ['11','23','37']:run('paired','paired/verify.py',i)
    (W/'diagnostic/replay').mkdir(exist_ok=True)
    for s in ('summarize','intervals'):run('diagnostic',s+'.py','replay')
    dest=W/'reader-output'
    if dest.exists():
        import tempfile
        dest=Path(tempfile.mkdtemp(prefix='audit-',dir=W))/'reader-output'
    run('reader','ae.py',str(dest))
    if dest!=W/'reader-output':shutil.copyfile(dest/'audit_full.csv',W/'reader-output/audit_full.csv')
    run('paired',str(R/'tools/check.py'),'--replayed')
    print('PASS offline replay')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',type=Path,help='Maintainers only. Stage from the original research tree.')
    ap.add_argument('--unpack',action='store_true')
    ap.add_argument('--replay',action='store_true')
    args=ap.parse_args()
    if args.stage: stage(args.stage)
    if args.unpack or args.replay:
        for k,x in json.loads((R/'assets.json').read_text()).items():
            if k!='server':unpack(k,x)
    if args.replay:replay()
