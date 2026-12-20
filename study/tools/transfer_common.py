"""Shared definitions for encoder-transfer selection and aggregate replay."""
from pathlib import Path
import numpy as np,csv
R=Path(__file__).resolve().parents[1]
W=R/'work/transfer'
D=R/'checks/transfer'
SEEDS=(11,23,37)
H=[8,12,16,24,32,48,64,96,128,192,256]
P=[(n,k) for n in (4,8,12,16,24,32,48,64,96,128) for k in (100,200,400)]
BANDS={'low':(900,930),'middle':(940,960),'high':(965,985)}
N=1790
def hits(x,y):return (x[:,:,None]==y[:,None,:]).any(1)
def complete(x,gold):return (hits(x,gold)|(gold<0)).all(1)
def menu():return [f'H{e}' for e in H]+[f'P{n}x{k}' for n,k in P]
def choose(cal):
    out={}
    for band,(l,u) in BANDS.items():
        opts=[]
        for e in H:
            for n,k in P:
                a,b=cal[f'H{e}'],cal[f'P{n}x{k}']
                if l*N<=1000*min(a,b) and 1000*max(a,b)<=u*N and abs(a-b)*100<=N:
                    opts.append((abs(a-b),abs(1000*(a+b)-(l+u)*N),e,n,k))
        if opts:
            _,_,e,n,k=min(opts);out[band]=(f'H{e}',f'P{n}x{k}')
        else:out[band]=None
    out['fixed']=('H256','P128x400')
    return out
def table(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def interval(d,seed=190579):
    rng=np.random.default_rng(seed)
    dist=np.concatenate([rng.choice(d,(100,len(d)),replace=True).mean(1) for _ in range(100)])
    return tuple(np.percentile(dist,[2.5,97.5]))
