from paired_core import *
faiss.omp_set_num_threads(cfg['threads'])
m=read(physical/'E.json')
f=physical/'E.index'
assert sha(f)==m['sha'] and m['rng']==cfg['rng']
h=faiss.read_index(str(f))
order=np.load(physical/'E_raw.npz')['order']
assert np.array_equal(order,np.random.default_rng(cfg['rng']['shuffle']).permutation(1000000))
assert h.hnsw.nb_neighbors(1)==32 and h.hnsw.efConstruction==200
db,q=dbq('fp32')
data={}
for ef in [128,16,24,32,48,64,96]:
    h.hnsw.efSearch=ef
    for k,tag in [(15,'H'),(5,'seeds')]:
        ids=h.search(q,k)[1]
        assert ids.min()>=0 and ids.max()<len(order)
        key=tag+str(ef)
        if ef==128:
            assert np.array_equal(order[ids],np.load(physical/'E_raw.npz')[key])
        else:data[key]=order[ids]
    log(seed,'E replay',ef)
save(out/'E_low_raw.npz',**data)
