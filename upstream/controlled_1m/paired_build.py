from paired_core import *
assert seed!=11
check()
letter=sys.argv[1]
kind,shuffle,m,eff=cfg['conditions'][letter]
db,q=dbq(kind);n=len(db)
order=np.random.default_rng(cfg['rng']['shuffle']).permutation(n) if shuffle else np.arange(n)
faiss.omp_set_num_threads(cfg['threads'])
assert faiss.omp_get_max_threads()==12
f=out/f'{letter}.index'
meta=out/f'{letter}.json'
if meta.exists():
    assert sha(f)==read(meta)['sha']
    h=faiss.read_index(str(f))
else:
    assert shutil.disk_usage(p).free>6*2**30
    h=faiss.IndexHNSWFlat(384,m,faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction=eff
    h.hnsw.rng=faiss.RandomGenerator(cfg['rng']['level'])
    batch=cfg['h_batch'];start=time.monotonic()
    log('BUILD',letter,kind,m,eff,shuffle)
    for i in range(0,n,batch):
        h.add(db[order[i:i+batch]])
        log(letter,h.ntotal,'elapsed',round(time.monotonic()-start,1),'peakMB',round(peak()/1e6))
    elapsed=time.monotonic()-start;rss=peak()
    assert h.ntotal==n
    levels=faiss.vector_to_array(h.hnsw.levels)
    ref=faiss.IndexHNSWFlat(384,m,faiss.METRIC_INNER_PRODUCT)
    ref.hnsw.rng=faiss.RandomGenerator(cfg['rng']['level'])
    assert np.array_equal(levels[:1000],[ref.hnsw.random_level()+1 for i in range(1000)])
    tmp=f.with_suffix('.tmp.index')
    faiss.write_index(h,str(tmp));tmp.replace(f)
    commit(meta,dict(letter=letter,settings=cfg['conditions'][letter],rng=cfg['rng'],batch=batch,threads=cfg['threads'],build_s=elapsed,peak_build_rss_bytes=rss,bytes=f.stat().st_size,sha=sha(f),level_sha=hashlib.sha256(levels).hexdigest(),graph_sha=hashlib.sha256(faiss.vector_to_array(h.hnsw.neighbors)).hexdigest(),order_sha=hashlib.sha256(order).hexdigest(),faiss=faiss.__version__,python=platform.python_version(),numpy=np.__version__,lock=sha(p/'inputs.lock.json')))
assert h.ntotal==n and h.hnsw.efConstruction==eff and h.hnsw.nb_neighbors(1)==m
assert read(meta)['order_sha']==hashlib.sha256(order).hexdigest()
data=dict(order=order.astype(np.int32))
# Search the freshly built graph. No wall-clock ranking of operating points.
for ef in cfg['h_ef']:
    h.hnsw.efSearch=ef
    raw=h.search(q,15)[1]
    five=h.search(q,5)[1]
    assert raw.min()>=0 and five.min()>=0
    data['seeds'+str(ef)]=order[five].astype(np.int32)
    log('different k5 vs k15 prefix',int(np.any(five!=raw[:,:5],axis=1).sum()),'set differences',int(np.any(np.sort(five)!=np.sort(raw[:,:5]),axis=1).sum()))
    data['H'+str(ef)]=order[raw].astype(np.int32)
    log(letter,'ef',ef)
save(out/f'{letter}_raw.npz',**data)
log('DONE',letter)

