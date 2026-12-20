"""Each embedding has its own exhaustive reference and separately trained refined PQ."""
import os
os.environ['OPENBLAS_NUM_THREADS']='6'
from paired_core import *
assert seed!=11
check()
kind=sys.argv[1];db,q=dbq(kind);n=len(db)
def exact():
    # Each score is computed in double. Row-ID breaks exact ties, retain 16 to report R15 ties.
    log('EXACT',kind,len(q))
    start=time.monotonic()
    v=np.ascontiguousarray(db,dtype='float64')
    y=q.astype('float64')
    ids=np.empty((len(q),16),np.int32);scores=np.empty(ids.shape,np.float64)
    for j in range(0,len(q),128):
        sim=y[j:j+128]@v.T
        for i,row in enumerate(sim,j):
            cutoff=np.partition(row,-16)[-16]
            keep=np.flatnonzero(row>=cutoff)
            ix=keep[np.lexsort((keep,-row[keep]))[:16]]
            ids[i]=ix;scores[i]=row[ix]
        del sim
        log('exact rows',min(j+128,len(q)),round(time.monotonic()-start,2))
    assert np.all(np.diff(scores,axis=1)<=0)
    if kind=='mixed':
        src0=np.load(root/'review_v6/main_exact.npz')
        assert np.array_equal(ids[358:1558],src0['top'])
        assert np.allclose(-np.diff(scores[358:1558],axis=1),src0['gaps'],atol=1e-12,rtol=0.)
    f=out/f'{kind}_exact.npz'
    save(f,ids=ids,scores=scores)
    commit(out/f'{kind}_exact.json',dict(sha=sha(f),seconds=time.monotonic()-start,peak=peak(),ties=[int((scores[:,k-1]-scores[:,k]<=cfg['eps']).sum()) for k in (1,5,15)]))
def pq():
    args=cfg['pq'];start=time.monotonic()
    faiss.omp_set_num_threads(args['threads'])
    sel=np.sort(np.random.default_rng(cfg['rng']['pqsample']).choice(n,args['train'],replace=False))
    assert np.array_equal(sel,np.load(kit/f'sensitivity/main_{seed}.npz')['training'])
    x=db[sel]
    coarse=faiss.IndexFlatIP(384)
    iv=faiss.IndexIVFFlat(coarse,384,args['nlist'],faiss.METRIC_INNER_PRODUCT)
    iv.cp.seed=cfg['rng']['pqinit'];iv.cp.niter=args['iterations'];iv.cp.spherical=True
    iv.train(x)
    cent=faiss.clone_index(coarse)
    h=faiss.IndexIVFPQ(cent,384,args['nlist'],args['M'],args['bits'],faiss.METRIC_INNER_PRODUCT)
    h.pq.cp.seed=cfg['rng']['pqinit'];h.pq.cp.niter=args['iterations']
    h.train(x)
    log('trained',kind)
    assert np.array_equal(coarse.reconstruct_n(0,1024),cent.reconstruct_n(0,1024))
    for i in range(0,n,args['batch']):h.add(db[i:i+args['batch']].copy())
    assert h.ntotal==n
    elapsed=time.monotonic()-start;rss=peak()
    f=out/f'{kind}_pq.index'
    faiss.write_index(h,str(f))
    raw={}
    for count,k in cfg['pq_menu']:
        h.nprobe=count
        a=h.search(q,k)[1]
        assert a.min()>=0
        rows=np.stack([b[np.argsort(-(db[b]@v))[:15]] for b,v in zip(a,q,strict=True)])
        raw[f'P{count}x{k}']=rows.astype(np.int32)
        log('PQ',kind,count,k)
    save(out/f'{kind}_pq.npz',training=sel,**raw)
    verify=None
    if kind=='mixed':
        expected=np.load(kit/f'sensitivity/main_{seed}.npz')['raw']
        verify=int(np.sum((raw['P24x100'][358:1558]!=expected).any(1)))
        log('changed PQ vs historical ordered 15',verify)
    commit(out/f'{kind}_pq.json',dict(sha=sha(f),bytes=f.stat().st_size,peak_build_rss_bytes=rss,build_s=elapsed,changed_archive=verify,train_sha=hashlib.sha256(sel).hexdigest(),rng=cfg['rng'],params=args))
if __name__=='__main__':
    assert kind in ['mixed','fp32']
    {'pq':pq,'exact':exact}[sys.argv[2]]()
    log('PASS',kind,sys.argv[2])

