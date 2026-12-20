"""Offline by default. Recreate cohorts and historical paths with --restore RAW WORK."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys


ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'study'
GEN=ROOT/'regenerate'


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def inventory():
    rows=(ROOT/'SHA256SUMS').read_text('ascii').splitlines()
    pins={n:h for h,n in (x.split('  ',1) for x in rows)}
    seen=set()
    for path in ROOT.rglob('*'):
        require(not path.is_symlink() and path.resolve()==path,'Unexpected link')
        name=path.relative_to(ROOT).as_posix()
        if not path.is_file() or name=='SHA256SUMS':
            continue
        with path.open('rb') as f:
            require(name in pins and hashlib.file_digest(f,'sha256').hexdigest()==pins[name],name)
        seen.add(name)
    require(len(rows)==len(pins) and seen==pins.keys(),'Missing or duplicate files')
    print('PASS',len(pins),'checked files',flush=True)


def run(*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONPATH='')
    subprocess.run([sys.executable,'-B','-u',*map(str,args)],check=True,cwd=ROOT,env=env)


def main():
    require(__debug__,'Use Python without -O')
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--inventory',action='store_true')
    modes.add_argument('--restore',nargs=2,type=Path,metavar=('RAW','WORK'))
    modes.add_argument('--paths',nargs=2,type=Path,metavar=('RAW','WORK'))
    pilot=p.add_mutually_exclusive_group()
    pilot.add_argument('--pilot',type=Path)
    pilot.add_argument('--fetch-pilot',action='store_true')
    a=p.parse_args()
    inventory()
    if a.inventory:return
    if a.paths or a.restore:
        raw,base=[x.resolve() for x in (a.restore or a.paths)]
        for i,x in enumerate((ROOT,raw,base)):
            for y in (ROOT,raw,base)[:i]:
                require(not x.is_relative_to(y) and not y.is_relative_to(x),'Separate directories')
        w,aux=base/'main',base/'legacy'
        if a.restore:
            require(not base.exists(),'Choose a new directory')
            require(a.pilot is not None or a.fetch_pilot,'Supply --pilot or --fetch-pilot')
            base.mkdir(mode=0o700, parents=True)
            flags=['--fetch-pilot'] if a.fetch_pilot else ['--pilot',a.pilot.resolve()]
            run(GEN/'reconstruct.py',STUDY,raw,w,*flags)
            run(GEN/'attach.py',STUDY,w)
            run(w/'driver/transfer.py','prepare','--study','wiki','--raw',raw,
                '--job',w/'job','--out',aux)
        run(ROOT/'paths/restore.py',raw,w,aux/'wiki')
        print('PASS historical paths and input regeneration. Results remain in the work directory.')
        return
    require(not (a.fetch_pilot or a.pilot),'Pilot options require --restore')
    run(STUDY/'verify_release.py')
    run(ROOT/'aggregate/effects.py',STUDY,'--ordered',ROOT/'evidence/holdout.npz')
    run(ROOT/'paths/restore.py')
    run(ROOT/'service/evidence.py')
    run(ROOT/'numeric.py')
    run(ROOT/'checks/replay.py')
    print('PASS offline numerical replay. No trial hardware or model inference used.')


if __name__=='__main__':
    main()
