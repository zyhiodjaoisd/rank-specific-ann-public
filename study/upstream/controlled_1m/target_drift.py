"""Quantify target drift between mixed and FP32 exact references, without requiring raw vectors."""
from pathlib import Path
import numpy as np,csv
p=Path(__file__).resolve().parent
a,b=(dict(np.load(p/'seed11'/f'{kind}_exact.npz')) for kind in ['mixed','fp32'])
gold=np.load(p/'gold.npy')
t=a['ids'];u=b['ids'];n=len(u)
has=lambda y:(gold==y[:,0,None]).any(1)
def overlap(k):return ((t[:,:k,None]==u[:,None,:k]).any(2)).sum(1)
def margin(d,k):return d['scores'][:,k-1]-d['scores'][:,k]
def cnt(x):return int(np.count_nonzero(x))
idx=np.arange(n)
rows=[]
for tag,s in [('cal',idx<358),('original',(idx>=358)&(idx<1158)),('additional',(idx>=1158)&(idx<1558)),('holdout',idx>=1558)]:
    z=dict(pool=tag,n=cnt(s),lost_gold_rank1=cnt(s&has(t)&~has(u)),gained_gold_rank1=cnt(s&~has(t)&has(u)))
    for k in (1,5,15):
        common=overlap(k);flip=s&(common!=k)
        z[f'set_changed_{k}']=cnt(flip);z[f'slots_replaced_{k}']=int((k-common[s]).sum())
        for name,d in [('mixed',a),('fp32',b)]:
            z[f'{name}_median_boundary_{k}_changed']=float(np.median(margin(d,k)[flip])) if flip.any() else ''
            z[f'{name}_median_boundary_{k}_same']=float(np.median(margin(d,k)[s&~flip]))
    rows.append(z)
    print(tag,'changed 1,5,15',*[z[f'set_changed_{k}'] for k in (1,5,15)],'lost/gained annotated rank1',z['lost_gold_rank1'],z['gained_gold_rank1'])
with (p/'results'/'target_drift.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

