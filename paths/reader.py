"""Use recorded seed-11 numerical output positions to rebuild NeMo prompts without a full ANN build."""
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    if '--job' not in sys.argv:
        raise SystemExit('Use --job WORK/main/job --raw RAW --out RESULTS --study nemo [--generate]')
    w=Path(sys.argv[sys.argv.index('--job')+1]).resolve().parent
    for sub,orig in (('driver','rebuild'),('tools','tools')):
        for f in (w/sub).glob('*.py'):
            if sha(f)!=sha(ROOT/'study'/orig/f.name):
                raise ValueError(f.name)
    sys.path.insert(0,str(w/'driver'))
    import readers as rd
    def use_positions(raw,job):
        rows,gold=rd.source(raw,job,slice(1558,None))
        with np.load(ROOT/'measurements/paired_paths.npz',allow_pickle=False) as z:
            paths={s:z[s] for s in 'HP'}
        h,p=[rd.complete(paths[s],gold) for s in 'HP']
        full={int(i):'H' if h[i] else 'P' for i in np.where(h!=p)[0]}
        rd.check(len(full)==58 and list(full.values()).count('H')==16,'Seed 11 disagreement set')
        needed={v for i in full for s in 'HP' for v in paths[s][i] if v>=0}
        body={i:t for i,t in rd.corpus(job) if i in needed}
        for i in sorted(full,key=lambda i:rd.key('nemo-'+str(i))):
            _,u,q,answers=rows[i]
            for side in 'HP':
                yield i,side,u,answers,[int(k) for k in paths[side][i] if k>=0],q,body,full,paths
    rd.nemo=use_positions
    rd.main()


if __name__=='__main__':main()
