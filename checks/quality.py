"""Rebuild hnswlib and replay the paired quality experiment on a regenerated main job."""
import os,sys,itertools,hashlib,json,subprocess,argparse
from pathlib import Path
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
if not __debug__:raise RuntimeError('Run with assertions enabled')
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'study/upstream/scnet8'))
from path_expand import expand
def digest(f):
    with f.open('rb') as a:return hashlib.file_digest(a,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
def match(a,b):return (a[:,:,None]==b[:,None,:]).any(1)
def n(x):return int(x.sum())
class Graph:
    def __init__(self):
        self.off=np.load(p/'offsets.npy')
        self.nb=np.fromfile(p/'neighbors.i32',dtype='<i4')
        assert len(self.nb)==self.off[-1]==56225725 and len(self.off)==1000001
    def __getitem__(self,i):return self.nb[self.off[i]:self.off[i+1]]
def replay(raw):
    result={k:np.full((2,3558,15),-1,dtype=np.int32) for k in raw}
    for i,v in enumerate(queries):
        cache={}
        def path(r):
            key=r.tobytes()
            if key not in cache:cache[key]=expand(r,v,2,graph,docs)[0][:15]
            return cache[key]
        for k,x in raw.items():
            r=x[i]; first=exact[i,0]
            original=path(r)
            if first in r:restored=original
            else:
                fixed=r.copy()
                fixed[0]=first
                fixed[1:]=r[np.argsort(-(docs[r]@v),kind='stable')[:4]]
                restored=path(fixed)
            result[k][0,i,:len(original)]=original
            result[k][1,i,:len(restored)]=restored
    return result
depths=(16,24,32,48,64,96,128,256,512,1024,2048)
pq=((24,100),(48,100),(64,200),(128,400))
bands={'low':(900,930),'mid':(940,960),'high':(965,985)}
def P(pair):return 'P%dx%d'%pair
def select(cal,efgrid=depths):
    N=358*5
    result={}
    for name,(lo,hi) in bands.items():
        opts=[]
        for ef,pair in itertools.product(efgrid,pq):
            a,b=cal['H'+str(ef)],cal[P(pair)]
            if min(a,b)*1000>=lo*N and max(a,b)*1000<=hi*N and abs(a-b)*100<=N:
                opts.append((abs(a-b),abs(1000*(a+b)-(lo+hi)*N),ef,*pair))
        result[name]=('H'+str(min(opts)[2]),P(min(opts)[3:])) if opts else None
    result.update(anchor98=('H256','P128x400'),anchor96=('H128','P64x200'))
    return result

def build(job,d,seed):
    order=np.load(job/f'{seed}_order.npy',allow_pickle=False)
    assert np.array_equal(order,np.random.default_rng(17120000+seed).permutation(1000000))
    order.astype('<i4').tofile(d/'order.i32')
    subprocess.run([str(work/'graph'),str(seed),str(job)],cwd=work,check=True)
def score(seed):
    d=work/f's{seed}'
    hits=np.fromfile(d/'hits.i32',dtype='<i4').reshape(len(depths),3558,5)
    assert hits.min()>=0 and hits.max()<1000000 and np.all(np.diff(np.sort(hits,axis=2),axis=2)>0)
    raw={f'H{ef}':a for ef,a in zip(depths,hits)}
    with np.load(p/f'{seed}_P_eval.npz',allow_pickle=False) as f:
        base={k:f[k] for k in f.files if k.endswith(('_ids','_paths'))}
    raw.update({P(k):base[P(k)+'_ids'].astype(np.int32) for k in pq})
    cal={k:n(match(a[:358],exact[:358])) for k,a in raw.items()}
    choices=select(cal)
    decision=dict(calibration_hits=cal,choices=choices)
    with (d/'selection.json').open('x') as s:json.dump(decision,s,indent=2)
    with np.load(p/f'{seed}_E_eval.npz',allow_pickle=False) as f:
        raw['F256']=f['H256_ids'].astype(np.int32)
        fp=f['H256_paths']
    paths=replay(raw)
    for k in [P(pair) for pair in pq]+['F256']:
        ref=fp if k=='F256' else base[k+'_paths']
        assert np.array_equal(paths[k],ref),('ordered path mismatch',k)
    def vec(k):
        r=match(raw[k],exact)
        full=[((gold<0)|match(path,gold)).all(1) for path in paths[k]]
        return np.column_stack((r.sum(1),r[:,0]&ann[:,0],*full,r,r&ann,raw[k][:,0]==exact[:,0])).astype('i1')
    z={k:vec(k) for k in raw}
    assert np.array_equal(np.stack([z[k][1558:,:4] for k in ('F256','P128x400')]),refdata[f'{seed}_E_high'])
    np.savez_compressed(d/'scores.npz',**z)
    print('Build',seed,choices,flush=True)
    if choices['high'] is None:return None
    h,b=[z[k][1558:].astype(float) for k in choices['high']]
    print('Full counts',int(h[:,2].sum()),int(b[:,2].sum()))
    return h-b
def report(diffs):
    if any(x is None for x in diffs):
        print('No complete three-build high band. Leave unmatched comparisons empty.')
        return
    a=np.stack(diffs)
    print('Rank differences',a[:,:,4:9].sum((0,1)))
    x=a[:,:,[0,2,3]].mean(0)
    x[:,0]/=5
    r=np.random.default_rng(171237)
    z=np.concatenate([x[r.integers(0,2000,(100,2000))].mean(1) for _ in range(100)])
    print('R5, coverage, restored coverage, in pp with 95% paired question intervals')
    print(np.round(np.column_stack((x.mean(0),np.percentile(z,[2.5,97.5],axis=0).T))*100,3))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',type=Path)
    parser.add_argument('work',type=Path)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--include',type=Path,help='Path containing hnswlib/hnswlib.h')
    g.add_argument('--rescore',type=Path,help='Earlier local run holding s11, s23 and s37/hits.i32')
    args=parser.parse_args()
    p=args.job.resolve()
    work=args.work.resolve()
    if work.is_relative_to(root) or work.is_relative_to(p) or work.exists():raise ValueError('Choose a fresh output directory outside job and archive')
    pins=read(here/'pins.json')
    for k,h in pins['quality'].items():
        if digest(p/k)!=h:raise ValueError('Reference inputs differ: '+k)
    docs=np.load(p/'fp32.npy',mmap_mode='r')
    queries=np.load(p/'fp32_q.npy',mmap_mode='r')
    assert all(x.dtype==np.float32 and x.offset==128 and x.flags.c_contiguous for x in [docs,queries])
    assert docs.shape==(1000000,384) and queries.shape==(3558,384)
    exact=np.load(p/'fp32_exact.npz')['ids'][:,:5]
    assert hashlib.sha256(np.ascontiguousarray(exact,dtype='<i8')).hexdigest()==pins['exact5']
    graph=Graph()
    gold=np.load(p/'gold.npy',allow_pickle=False)
    ann=match(gold,exact)
    assert n(ann[1558:,0])==1661
    refdata=dict(np.load(root/'evidence/holdout.npz',allow_pickle=False))
    work.mkdir(parents=True)
    if args.include:
        inc=args.include.resolve()
        for name,h in pins['headers'].items():
            if digest(inc/'hnswlib'/name)!=h:raise ValueError('Wrong header '+name)
        subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-pthread','-march=native','-I',str(inc),str(here/'graph.cpp'),'-o',str(work/'graph')],check=True)
    results=[]
    for seed in [11,23,37]:
        d=work/f's{seed}'
        d.mkdir()
        if args.include:build(p,d,seed)
        else:(d/'hits.i32').write_bytes((args.rescore/d.name/'hits.i32').read_bytes())
        results.append(score(seed))
    report(results)
