"""Synthetic cross-machine fixture. No corpus data or pretrained weights required."""
from bench import *
from placement import check_node,snapshot
D=r/'synthetic'
def fixture():
    faiss.omp_set_num_threads(1)
    rng=np.random.default_rng(737)
    # Integer-valued dot products avoid nondeterministic FP32 boundary ties.
    x=rng.integers(-24,25,(4096,384)).astype(np.float32)/256
    order=rng.permutation(len(x)).astype(np.int32)
    h=faiss.IndexHNSWFlat(384,16,faiss.METRIC_INNER_PRODUCT)
    h.add(x[order])
    pq=faiss.IndexIVFPQ(faiss.IndexFlatIP(384),384,32,16,4,faiss.METRIC_INNER_PRODUCT)
    pq.cp.niter=5
    pq.pq.cp.niter=4
    pq.train(x);pq.add(x)
    D.mkdir(exist_ok=True)
    faiss.write_index(h,str(D/'h.index'))
    faiss.write_index(pq,str(D/'p.index'))
    np.save(D/'order.npy',order)
    np.save(D/'vectors.npy',x)
    print('Synthetic fixture saved',flush=True)
def check(mode):
    import matplotlib.pyplot as plt
    import io
    fig=plt.figure();fig.text(.2,.5,'SCNet8');fig.savefig(io.BytesIO(),format='pdf');plt.close(fig)
    assert np.__version__=='2.4.6' and faiss.__version__=='1.16.0' and sys.version_info[:2]==(3,12)
    assert all(p['num_threads']==1 for p in threadpool_info())
    log('runtime',platform.release(),platform.libc_ver(),sys.version.split()[0],faiss.__version__,np.__version__,faiss.get_compile_options())
    foreign=sorted(set(line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                       if '.so' in line and str(r)+'/' not in line))
    if foreign:raise RuntimeError('unexpected shared library: '+str([Path(f).name for f in foreign]))
    if mode=='cluster':
        log('Placement',check_node())
    else:
        assert mode in ('reference','local')
        assert not os.getenv('SLURM_JOB_ID')
    cpus=topology()[:8]
    assert len(cpus)==8
    os.sched_setaffinity(0,set(cpus))
    faiss.omp_set_num_threads(1)
    h=faiss.read_index(str(D/'h.index'));pq=faiss.read_index(str(D/'p.index'))
    order=np.load(D/'order.npy')
    f=D/'vectors.npy'
    db,proof=single_store({'C':h},order,f,digest(f))
    x=np.load(f);assert np.array_equal(db[:],x)
    svc=Service.__new__(Service)
    svc.ix={'C':h,'P':pq}
    svc.order=order;svc.docs=db
    svc.queries=x[:2358].copy()
    svc.g=[np.array([(i+1)%len(x),(i+7)%len(x)],dtype=np.int32) for i in range(len(x))]
    ref={};count=0
    # All returned IDs, including padded slots, are checked by query.
    for name in ('C32','P24x100','M_C32_P24x100','S_C32_P24x100'):
        for w in (1,2,4,8):
            for branch in (['serial','split'] if w>1 and '_' in name else ['serial']):
                a,stat=measure(svc,cpus[:w],branch,name,np.arange(358),np.arange(358,2358))
                assert stat['processes']==w and stat['pss_kib']>0
                assert np.all(a[:,1]<a[:,2]) and np.all(a[:,2]<a[:,3])
                sig=hashlib.sha256(a[:,5:].copy()).hexdigest()
                assert ref.setdefault(name,sig)==sig,(w,branch,name)
                count+=len(a)
        log('consistent across workers',name,ref[name][:12])
    if mode=='reference':
        save(D/'reference.json',ref)
    else:
        expected=read(D/'reference.json')
        delta=[k for k in expected if expected[k]!=ref.get(k)]
        print('Reference mismatches:',delta,flush=True)
        assert not delta, 'Review SIMD or index compatibility'
    if mode=='cluster':log('End',check_node())
    print('SCNET8_'+mode.upper()+'_PASS synthetic_queries='+str(count)+' corpus_queries=0',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='reference':fixture()
    check(sys.argv[1])
