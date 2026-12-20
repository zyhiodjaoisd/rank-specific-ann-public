"""Compare sorted timing distributions and outcome counts with the pinned tables."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,io,math,sys,zipfile
import numpy as np
HERE=Path(__file__).resolve().parent
SOURCE='f6b8e3751c65c47885aa095d2bdba868ed4d798f0a95677466d366de915cb93b'
PINS={'metrics.npz':'9d7c2b738eb538bd2debe806be821daf4b19a78bb1aa8afabc836bea546ca1c1','rounds.csv':'80f225461798081b38bf5d4c734570891719215686b221bf1ac6971e8cb1838f'}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def verify_file(p,h):
    with p.open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==h,'digest mismatch '+p.name)
def key(r):
    return (int(r['seed']),r['setting'],int(r['workers']),r['mode'])
def same(r,k,x):
    need(math.isclose(float(r[k]),float(x),rel_tol=1e-11,abs_tol=1e-10),f'{key(r)} {k}')
def run(source):
    verify_file(source,SOURCE)
    for n,h in PINS.items():verify_file(HERE/n,h)
    with np.load(HERE/'metrics.npz',allow_pickle=False) as z:
        need(set(z.files)=={'delta','wall','hist','i5_sum'},'unexpected array')
        delta,wall,hist,sums=[z[k] for k in ('delta','wall','hist','i5_sum')]
    need((delta.shape,wall.shape,hist.shape,sums.shape)==((823,2358,3),(823,2),(58,2,128),(58,2)),'shape')
    need((delta>=0).all() and (wall>0).all() and (hist>=0).all() and np.isfinite(sums).all(),'range')
    with (HERE/'rounds.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    rounds={(*key(r),int(r['rep']),r['pool']):r for r in rows}
    settings=sorted(set(k[:2] for k in rounds))
    runs=sorted(set(k[:5] for k in rounds))
    need(len(rounds)==len(rows)==1646 and len(settings)==58 and len(runs)==823,'key counts')
    grouped=defaultdict(list)
    total=quality=0
    for j,k in enumerate(runs):
        for b,(pool,sl) in enumerate([('cal',slice(0,358)),('holdout',slice(358,None))]):
            row=rounds.pop((*k,pool))
            d=delta[j,sl].cumsum(axis=0)
            n=len(d)
            need(n==int(row['queries']) and d.min()>0 and d[:,0].sum()+d[:,2].sum()==d[:,1].sum(),'time check')
            total+=n
            for ix,prefix in enumerate(('ann_','','expand_')):
                if ix!=2:same(row,prefix+'p50_ms',np.median(d[:,ix])*1e-6)
                same(row,prefix+'p95_ms',np.quantile(d[:,ix],.95)*1e-6)
            same(row,'qps',n*1e9/wall[j,b])
            grouped[k[:4]+(pool,)].append(row)
    need(not rounds and total==1940634,'queries')
    with zipfile.ZipFile(source) as a:
        for b,(pool,name,n) in enumerate([('cal','calibration',358),('holdout','operating_points',2000)]):
            raw=a.read('checks/scnet8/summary/'+name+'.csv')
            for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
                need(row['pool']==pool and int(row['queries'])==n,'pool')
                k=key(row)
                reps=grouped.pop((*k,pool))
                need(len(reps)==int(row['repeats']),'repeats')
                for metric in ('p95_ms','qps'):
                    same(row,metric,np.median([float(r[metric]) for r in reps]))
                i=settings.index(k[:2])
                h=hist[i,b]
                codes=np.arange(128)
                need(h.sum()==n and h[(codes&33)==32].sum()==0,'impossible hit flags')
                for m,bit in [('r1_pct',32),('first_in_five_pct',1),('coverage_pct',64)]:
                    same(row,m,round(100*int(h[(codes&bit)!=0].sum())/n,7))
                same(row,'r5_pct',round(100*sum(int(h[(codes&(1<<r))!=0].sum()) for r in range(5))/(5*n),7))
                same(row,'full',h[(codes&64)!=0].sum())
                same(row,'i5',sums[i,b]/n)
                quality+=1
    need(not grouped and quality==350,'summary rows')
    print('PASS 823 traces, 1,940,634 request durations, 1,646 timing rows, 350 quality rows')
    print('Outcome histograms and I5 sums only. No original request ordering, IDs or vector recomputation.')
if __name__=='__main__':
    if len(sys.argv)!=2:sys.exit('Usage: python timing.py PATH_TO_rank-specific-ann-source.zip')
    run(Path(sys.argv[1]))
