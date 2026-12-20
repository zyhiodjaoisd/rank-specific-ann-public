"""Replay refined FP32 IVF-PQ, using actual Faiss postings. Only run after the serial queue."""
from paired_core import *
faiss.omp_set_num_threads(cfg['pq']['threads'])
file=physical/'fp32_pq.index'
assert sha(file)==read(file.with_suffix('.json'))['sha']
iv=faiss.read_index(str(file))
db,q=dbq('fp32')
assert iv.ntotal==len(db) and iv.nlist==1024 and iv.metric_type==faiss.METRIC_INNER_PRODUCT
gt=np.load(out/'fp32_exact.npz')['ids'][:,:5]
archive=np.load(physical/'fp32_pq_eval.npz')
lists=iv.invlists
owner=np.full(len(db),-1,np.int32)
n=0
for c in range(iv.nlist):
    size=lists.list_size(c)
    if not size:continue
    ids=lists.get_ids(c)
    try:
        arr=faiss.rev_swig_ptr(ids,size).copy()
    finally:
        lists.release_ids(c,ids)
    assert arr.min()>=0 and arr.max()<len(db)
    owner[arr]=c
    n+=size
assert n==len(db) and owner.min()>=0
which=owner[gt]
ds,cent=iv.quantizer.search(q,iv.nlist)
assert np.array_equal(np.sort(cent,axis=1),np.broadcast_to(np.arange(iv.nlist),cent.shape))
assert (np.diff(ds,axis=1)<=0).all()
inv=np.empty(cent.shape,np.int16)
np.put_along_axis(inv,cent,np.arange(1,iv.nlist+1,dtype=np.int16)[None,:],axis=1)
rank=np.take_along_axis(inv,which,axis=1)
store=dict(gt=gt,owner=owner,list_id=which,centroid_rank=rank,centroids=cent.astype('int16'))
for count,k in cfg['pq_menu']:
    name=f'P{count}x{k}'
    iv.nprobe=count
    probes=iv.quantizer.search(q,count)[1]
    rows=iv.search(q,k)[1]
    assert rows.min()>=0 and np.all(np.diff(np.sort(rows,axis=1),axis=1)>0)
    membership=np.zeros(cent.shape,bool)
    np.put_along_axis(membership,probes,True,axis=1)
    assert np.take_along_axis(membership,owner[rows],axis=1).all()
    scanned=np.take_along_axis(membership,which,axis=1)
    short=(rows[:,:,None]==gt[:,None,:]).any(1)
    rerank=np.stack([a[np.argsort(-(db[a]@v))[:15]] for a,v in zip(rows,q,strict=True)])
    assert np.array_equal(rerank,archive[name+'_direct'])
    assert np.array_equal(rerank[:,:5],archive[name+'_ids'])
    kept=(rerank[:,:5,None]==gt[:,None,:]).any(1)
    assert (scanned|~short).all() and (short|~kept).all()
    for label,x in dict(scanned=scanned,short=short,kept=kept,probes=probes.astype('int16'),rows=rows.astype('int32')).items():
        store[name+'_'+label]=x
    log('IVF',seed,name,'rank/probe disagreements',int((scanned!=(rank<=count)).sum()),'lost before/after rerank',int((scanned&~short).sum()),int((short&~kept).sum()))
save(out/'posting.npz',**store)
log('PASS postings',seed)
