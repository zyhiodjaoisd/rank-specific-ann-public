"""Rebuild the post-review intervention traces from the original million-row experiment."""
import os,sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(p.read_text('utf-8-sig'))
def inputs(c,sub):
    d=c/'rq3/data'
    for n,h in js(d/'graph.json').items():assert sha(d/n)==h
    for n,k in [('fp32','db'),('fp32_q','queries')]:assert sha(c/(n+'.npy'))==js(c/'fp32_ready.json')[k]
    off=np.load(d/'offsets.npy')
    nb=np.fromfile(d/'neighbors.i32',dtype='<i4')
    assert len(off)==1000001 and off[-1]==len(nb)
    class Graph:
        def __getitem__(self,i):return nb[off[i]:off[i+1]]
    db=np.load(c/'fp32.npy',mmap_mode='r')
    q=np.load(c/'fp32_q.npy')
    assert db.shape==(1000000,384) and q.shape==(3558,384)
    return db,q,Graph()
def rerun(ids,q,db,g,width):
    out=np.full((len(q),15),-1,np.int32)
    for i,(x,v) in enumerate(zip(ids,q,strict=True)):
        raw=db[x]@v
        base=dict(zip(x,raw.tolist()))
        scores=base.copy()
        seeds=x[np.argsort(-raw)[:width]]
        for step in range(2):
            new=set()
            for u in seeds:
                a=g[u]
                if not len(a):continue
                sims=db[a]@v
                w=np.exp((sims.astype(float)-sims.max())/.05)
                w/=w.sum()
                bonus=.5*max(0,base[u])*(.5**step)
                for j,s,b in zip(a,sims,w*bonus):
                    if j not in base:base[j]=float(s);new.add(j)
                    scores[j]=scores.get(j,base[j])+b
            if not step:seeds=sorted(new,key=lambda u:(-base[u],u))[:2]
        top=sorted(scores,key=lambda u:(-scores[u],u))[:15]
        out[i,:len(top)]=top
    return out
def flat(idx,db,q):
    import faiss
    faiss.omp_set_num_threads(2)
    assert faiss.__version__=='1.16.0'
    orig=faiss.read_index(str(idx))
    assert orig.nlist==1024 and orig.ntotal==len(db)
    quant=faiss.clone_index(orig.quantizer)
    index=faiss.IndexIVFFlat(quant,384,1024,faiss.METRIC_INNER_PRODUCT)
    part=np.full(len(db),-1,np.int64)
    def members(lists,i):
        n=lists.list_size(i)
        if not n:return np.empty(0,np.int64)
        ptr=lists.get_ids(i)
        try:return faiss.rev_swig_ptr(ptr,n).copy()
        finally:lists.release_ids(i,ptr)
    for i in range(1024):part[members(orig.invlists,i)]=i
    assert part.min()>=0 and index.is_trained
    ids=np.arange(len(db),dtype=np.int64)
    ptr=faiss.swig_ptr
    index.add_core(len(db),ptr(db),ptr(ids),ptr(part))
    assert index.ntotal==len(db)
    for i in range(1024):
        assert np.array_equal(np.sort(members(orig.invlists,i)),np.sort(members(index.invlists,i)))
    ans={}
    for n in [24,48,64,96,128]:
        index.nprobe=n
        x=index.search(q,5)[1].astype('int32')
        assert x.min()>=0
        ans['F'+str(n)]=x
        print('IVF-Flat',n,flush=True)
    return ans
def run(c,out,mode):
    out.mkdir(exist_ok=True,parents=True)
    db,q,g=inputs(c,None)
    for s in (11,23,37):
        d=c/('seed11' if s==11 else 'paired/s'+str(s))
        sub=c/'paired'/('s'+str(s))
        exact=np.load(sub/'fp32_exact.npz')['ids'][:,:5]
        def hits(x):return int((x[:358,:,None]==exact[:358,None,:]).any(1).sum())
        h=np.load(d/'E_eval.npz')['H256_ids']
        if mode=='flat':
            idx=d/'fp32_pq.index'
            assert sha(idx)==js(d/'fp32_pq.json')['sha']
            lib=flat(idx,db,q)
            m=hits(h)
            valid=[(abs(m-hits(x)),int(k[1:]),k) for k,x in lib.items()
                   if 965*1790<=1000*min(m,hits(x)) and 1000*max(m,hits(x))<=985*1790 and 100*abs(m-hits(x))<=1790]
            for k in sorted({'F128'}|({min(valid)[2]} if valid else set())):
                lib[k+'_paths']=rerun(lib[k],q,db,g,2)
            print(s,'counts',m,{k:hits(x) for k,x in lib.items() if '_' not in k},valid,flush=True)
            np.savez_compressed(out/f'flat{s}.npz',**lib)
            continue
        for a,f,n in [('H','E','H256'),('P','fp32_pq','P128x400')]:
            z=np.load(d/(f+'_eval.npz'))
            x,y=z[n+'_ids'],z[n+'_direct']
            assert np.array_equal(x,y[:,:5])
            data={}
            for count,ids0 in [(5,x),(15,y)]:
                for w in (2,1,3,5):
                    a1=rerun(ids0,q,db,g,w)
                    if count==5 and w==2:
                        assert np.array_equal(a1,z[n+'_paths'][0]),np.any(a1!=z[n+'_paths'][0],axis=1).sum()
                    data[f'k{count}_s{w}']=a1
                print(s,a,count,'all widths',flush=True)
            np.savez_compressed(out/f'width{s}{a}.npz',**data)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use normal Python')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('corpus',type=Path)
    ap.add_argument('mode',choices=['width','flat'])
    ap.add_argument('--out',type=Path,default=ROOT/'work/boundaries')
    args=ap.parse_args()
    run(args.corpus,args.out,args.mode)
