"""Build paired, deterministic CPU indexes on the support-enriched induced subgraph."""
import sys,time,hashlib,json,os
from transfer_common import *
from run_boundaries import rerun,sha
import faiss
assert faiss.__version__=='1.16.0'
def exact(db,q):
    # Tile the database to bound peak memory. Resolve equal scores by original ID.
    ids=np.empty((len(q),6),'i4')
    scores=np.empty((len(q),6),'f8')
    y=q.astype('f8')
    for i in range(0,len(q),128):
        count=min(128,len(q)-i)
        best=np.full((count,6),-np.inf);idx=np.full((count,6),-1,'i4')
        for j in range(0,len(db),8192):
            s=y[i:i+count]@db[j:j+8192].astype('f8').T
            for r,row in enumerate(s):
                ix=np.flatnonzero(row>=np.partition(row,-6)[-6])
                a=np.r_[best[r],row[ix]];b=np.r_[idx[r],ix+j]
                z=np.lexsort((b,-a))[:6]
                best[r]=a[z];idx[r]=b[z]
        ids[i:i+count]=idx;scores[i:i+count]=best
    assert ids.min()>=0
    for i in np.linspace(0,len(q)-1,16,dtype=int):
        s=np.concatenate([db[j:j+4096].astype('f8')@y[i] for j in range(0,len(db),4096)])
        assert np.array_equal(np.argsort(-s,kind='stable')[:6],ids[i])
        assert np.max(abs(s[ids[i]]-scores[i]))<1e-12
    return ids,scores
def wiki_reference(src):
    folder=W/'wiki'
    allrows=np.load(folder/'gold.npy')
    keep=np.ones(3024,bool)
    results={}
    for rep in ['bge','e5']:
        v=np.load(folder/f'{rep}.npy',mmap_mode='r')
        assert v.shape==(103024,384 if rep=='bge' else 768)
        ix,scores=exact(v[3024:],v[:3024])
        eligible=np.min(-np.diff(scores),axis=1)>1e-12
        keep&=eligible
        print(rep,'strict ranks, candidate pool + evaluation',eligible[:1024].sum(),eligible[1024:].sum(),flush=True)
        tok=np.load(src/'tokens.npy',mmap_mode='r')[:100000] if rep=='bge' else np.load(folder/'tokens.npy',mmap_mode='r')[3024:]
        equal=np.zeros((len(ix),5),bool)
        for j in range(0,len(ix),64):
            t=tok[ix[j:j+64]]
            equal[j:j+64]=np.all(t[:,:5]==t[:,1:6],axis=2)
        results[rep]=(ix,scores,equal)
    assert keep[:1024].sum()>=358
    use=np.r_[np.flatnonzero(keep[:1024])[:358],np.arange(1024,3024)]
    assert not (set(allrows[use[:358]].ravel())&set(allrows[1024:].ravel())-{-1})
    for rep,(ix,scores,equal) in results.items():
        np.savez_compressed(folder/(rep+'_exact.npz'),ids=ix[use],scores=scores[use],mu=np.array([],int),
            gold=allrows[use],source=np.arange(100000,dtype='i4'),vectors=sha(folder/(rep+'.npy')),
            same=equal[use],cal_scores=scores[:1024],use=use,question_hash=np.load(folder/'row_hash.npy')[use])
def run(rep,wiki=False,*,destination=None):
    faiss.omp_set_num_threads(1)
    start=time.monotonic()
    def log(*a):
        print(rep,round(time.monotonic()-start,1),*a,flush=True)
        if time.monotonic()-start>5400:raise TimeoutError
    folder=W/'wiki' if wiki else W
    v=np.load(folder/(rep+'.npy'),mmap_mode='r')
    if wiki:
        z=np.load(folder/(rep+'_exact.npz'))
        assert str(z['vectors'])==sha(folder/(rep+'.npy'))
        q,db=v[z['use']],v[3024:];ids,scores=z['ids'],z['scores']
        off=np.load(folder/'off.npy');nb=np.memmap(folder/'nb.i32','<i4','r')
    else:
        q,db=v[:3558],v[3558:]
        z=np.load(W/'slice.npz');off=z['off'];nb=z['nb']
    gold=z['gold'];d=db.shape[1]
    assert len(off)==len(db)+1 and off[-1]==len(nb)
    assert db.shape==(100000 if wiki else 65536,{'bge':384,'e5':768}[rep]) and v.dtype==np.float32
    class Graph:
        def __getitem__(self,i):return nb[off[i]:off[i+1]]
    graph=Graph()
    if not wiki:ids,scores=exact(db,q)
    log('exhaustive',np.sum(np.min(-np.diff(scores),axis=1)<=1e-12))
    if not wiki:np.savez_compressed((destination or W)/(rep+'_exact.npz'),ids=ids,scores=scores,mu=z['mu'],gold=gold,source=z['ids'],vectors=sha(W/(rep+'.npy')))
    for seed in SEEDS:
        order=np.random.default_rng(17120000+seed).permutation(len(db)).astype('i4')
        train=np.sort(np.random.default_rng(seed).choice(len(db),32768,replace=False))
        h=faiss.IndexHNSWFlat(d,32,faiss.METRIC_INNER_PRODUCT)
        h.hnsw.efConstruction=200;h.hnsw.rng=faiss.RandomGenerator(seed)
        for i in range(0,len(order),8192):h.add(db[order[i:i+8192]])
        log(seed,'HNSW')
        lib={}
        def search_h(ef,Q):
            h.hnsw.efSearch=ef
            x=h.search(Q,5)[1];assert x.min()>=0
            return order[x]
        # For 2Wiki retain only query-sized answers, then release graph storage before PQ.
        if wiki:
            all_h={f'H{ef}':search_h(ef,q) for ef in H}
            lib.update({k:v[:358] for k,v in all_h.items()})
            del h
        else:
            for ef in H:lib[f'H{ef}']=search_h(ef,q[:358])
        coarse=faiss.IndexFlatIP(d)
        part=faiss.IndexIVFFlat(coarse,d,256,faiss.METRIC_INNER_PRODUCT)
        part.cp.niter=15;part.cp.seed=seed;part.cp.spherical=True;part.train(db[train])
        iv=faiss.IndexIVFPQ(coarse,d,256,d//8,8,faiss.METRIC_INNER_PRODUCT)
        iv.pq.cp.seed=seed;iv.pq.cp.niter=15;iv.train(db[train])
        for i in range(0,len(db),4096):iv.add(db[i:i+4096])
        assert iv.ntotal==len(db) and (wiki or h.ntotal==len(db))
        log(seed,'IVFPQ')
        def search_p(n,k,Q):
            iv.nprobe=n
            a=iv.search(Q,k)[1]
            if a.min()<0:
                assert wiki and (a>=0).sum(1).min()>=5
                a=[b[b>=0] for b in a]
            return np.stack([b[np.lexsort((b,-(db[b]@v)))[:5]] for b,v in zip(a,Q,strict=True)]).astype('i4')
        for n,k in P:lib[f'P{n}x{k}']=search_p(n,k,q[:358])
        cal={k:int(hits(t,ids[:358,:5]).sum()) for k,t in lib.items()}
        pairs=choose(cal);log(seed,pairs)
        save={'cal':np.stack([lib[k] for k in menu()]),'train':train,'order':order}
        for k in sorted({key for pair in pairs.values() if pair for key in pair}):
            x=(all_h[k] if wiki else search_h(int(k[1:]),q)) if k[0]=='H' else search_p(*map(int,k[1:].split('x')),q)
            assert np.array_equal(x[:358],lib[k])
            save[k]=x;save[k+'_paths']=rerun(x,q,db,graph,2)
        np.savez_compressed((destination or folder)/f'{rep}_{seed}.npz',**save)
        log(seed,'stored')
        del iv,coarse,part
        if not wiki:del h
def run_wiki(rep):
    # An independently launched waiting job can reuse a completed run with identical source and inputs.
    folder=W/'wiki'
    lock=folder/(rep+'.lock')
    receipt=folder/(rep+'_complete.json')
    inputs=[Path(__file__),folder/(rep+'.npy'),folder/(rep+'_exact.npz'),folder/'nb.i32',folder/'off.npy']
    out=[folder/f'{rep}_{s}.npz' for s in SEEDS]
    def fingerprints():return {x.name:sha(x) for x in inputs+out}
    start=time.monotonic()
    while True:
        if receipt.exists():
            assert json.loads(receipt.read_bytes())==fingerprints()
            print('Already verified',rep)
            return
        try:lock.mkdir()
        except FileExistsError:
            if time.monotonic()-start>5400:raise TimeoutError('lock')
            time.sleep(15)
        else:break
    try:
        if not receipt.exists():
            if any(p.exists() for p in out):raise RuntimeError('Review partial outputs before continuing')
            run(rep,True)
            tmp=receipt.with_suffix('.tmp')
            tmp.write_text(json.dumps(fingerprints()))
            tmp.replace(receipt)
    finally:lock.rmdir()
if __name__=='__main__':
    if sys.argv[1]=='wiki-exact':wiki_reference(Path(sys.argv[2]))
    elif '--wiki' in sys.argv:run_wiki(sys.argv[1])
    else:run(sys.argv[1])
