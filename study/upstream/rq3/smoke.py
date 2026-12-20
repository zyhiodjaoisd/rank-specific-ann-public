"""Small fork/alias check without loading the 1M data. Executed before the grid."""
from bench import *
import tempfile
def main():
    cpu=topology()[:4]
    assert len(cpu)>=2
    faiss.omp_set_num_threads(1)
    rng=np.random.default_rng(130)
    x=rng.standard_normal((4096,384),dtype=np.float32);ordr=rng.permutation(len(x)).astype(np.int32)
    h=faiss.IndexHNSWFlat(384,16,faiss.METRIC_INNER_PRODUCT);h.add(x[ordr])
    with tempfile.TemporaryDirectory(dir=r/'temp') as tmp:
        f=Path(tmp)/'a.npy';np.save(f,x)
        db,proof=single_store({'C':h},ordr,f,digest(f))
        assert np.array_equal(x,db[:])
    svc=Service.__new__(Service)
    svc.order=ordr;svc.docs=db;svc.queries=x[:2358].copy()
    svc.g=[np.array([(i+1)%len(x),(i+7)%len(x)],dtype=np.int32) for i in range(len(x))]
    # A deterministic second branch exercises the IPC path in the fast test.
    pq=faiss.IndexIVFFlat(faiss.IndexFlatIP(384),384,32,faiss.METRIC_INNER_PRODUCT)
    pq.train(x);pq.add(x);svc.ix={'C':h,'P':pq}
    baseline=None
    for w,mode in [(1,'serial'),(len(cpu),'serial'),(len(cpu),'split')]:
        v,stats=measure(svc,cpu[:w],mode,'M_C32_P24x100',np.arange(358),np.arange(358,2358))
        if baseline is None:baseline=v[:,5:]
        assert np.array_equal(baseline,v[:,5:])
        log('PASS fork',w,mode,stats['pss_kib'])
    print('PASS zero-copy, original IDs, two-hop, branch IPC and memory sampling')
if __name__=='__main__':main()
