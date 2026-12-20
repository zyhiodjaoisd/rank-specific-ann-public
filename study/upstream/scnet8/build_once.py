"""Time the original seed-11 recipes without replacing the indexes used for search."""
from bench import *
def build(out,arm):
    params=read(file('config.json'));old=read(file('build.json'))['11_'+arm]
    assert params['seed']==11 and params['rng']==old['rng']
    pq=params['pq'];is_p=arm=='P'
    threads=pq['threads'] if is_p else 8
    cpus=topology()[:threads]
    assert len(cpus)==threads
    os.sched_setaffinity(0,set(cpus))
    faiss.omp_set_num_threads(threads)
    assert faiss.omp_get_max_threads()==threads
    freq_before=sample(cpus)
    db=arr('docs');assert db.shape==(1000000,384)
    rng=params['rng'];n,d=db.shape
    order=arr('11_order')
    assert np.array_equal(order,np.random.default_rng(rng['shuffle']).permutation(n))
    if is_p:
        assert pq==old['params']
        start=now()
        ids=np.sort(np.random.default_rng(rng['pqsample']).choice(n,pq['train'],replace=False))
        x=db[ids]
        coarse=faiss.IndexFlatIP(d)
        iv=faiss.IndexIVFFlat(coarse,d,pq['nlist'],faiss.METRIC_INNER_PRODUCT)
        iv.cp.seed=rng['pqinit'];iv.cp.niter=pq['iterations'];iv.cp.spherical=True
        iv.train(x)
        cent=faiss.clone_index(coarse)
        h=faiss.IndexIVFPQ(cent,d,pq['nlist'],pq['M'],pq['bits'],faiss.METRIC_INNER_PRODUCT)
        h.pq.cp.seed=rng['pqinit'];h.pq.cp.niter=pq['iterations']
        h.train(x)
        assert np.array_equal(cent.reconstruct_n(0,pq['nlist']),coarse.reconstruct_n(0,pq['nlist']))
        trained=now()
        for i in range(0,n,pq['batch']):h.add(db[i:i+pq['batch']].copy())
        end=now()
        assert hashlib.sha256(ids).hexdigest()==old['train_sha']
        h.nprobe=24
    else:
        assert params['conditions'][arm]==old['settings']
        _,shuffle,m,ef=old['settings'];assert shuffle
        assert hashlib.sha256(order.astype(np.int64)).hexdigest()==old['order_sha']
        h=faiss.IndexHNSWFlat(d,m,faiss.METRIC_INNER_PRODUCT)
        h.hnsw.efConstruction=ef;h.hnsw.rng=faiss.RandomGenerator(rng['level'])
        bs=params['h_batch'];start=trained=now()
        for i in range(0,n,bs):
            h.add(db[order[i:i+bs]])
            if h.ntotal%250000==0:log('timing build',arm,h.ntotal)
        end=now()
        assert hashlib.sha256(faiss.vector_to_array(h.hnsw.levels)).hexdigest()==old['level_sha']
        h.hnsw.efSearch=256
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert h.ntotal==n
    test=h.search(arr('fp32_q')[:32],5)[1]
    assert test.shape==(32,5) and 0<=test.min() and test.max()<n
    result=dict(before=freq_before,after=sample(cpus),arm=arm,seed=11,build_s=(end-start)/1e9,train_s=(trained-start)/1e9,add_s=(end-trained)/1e9,threads=threads,
                cpus=cpus,peak_kib=peak,ntotal=n,archive=old['sha'],kernel=platform.release(),profile=read(out/'stamp.json')['profile'],
                stamp=digest(out/'stamp.json'),used_for_retrieval=False)
    log('PASS Linux build',arm,result['build_s'])
    save(out/('build_'+arm+'.json'),result)
if __name__=='__main__':build(Path(sys.argv[1]),sys.argv[2])
