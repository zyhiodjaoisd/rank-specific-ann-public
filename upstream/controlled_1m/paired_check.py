"""Check exactness of directed distance labels on every L0 edge, and original ID lookup."""
from paired_core import *
assert seed!=11
def validate(k):
    m=read(out/(k+'.json'))
    f=out/(k+'.index')
    assert sha(f)==m['sha']
    model=faiss.read_index(str(f))
    kind=cfg['conditions'][k][0]
    db,q=dbq(kind)
    d=dict(np.load(out/(k+'_graph.npz')))
    order=np.load(out/(k+'_raw.npz'))['order']
    n=len(order);entry=model.hnsw.entry_point
    assert order[entry]==d['entry_id']
    offset=faiss.vector_to_array(model.hnsw.offsets).astype(np.int64)
    links=faiss.vector_to_array(model.hnsw.neighbors)
    assert np.array_equal(faiss.vector_to_array(model.hnsw.levels)-1,d['all_level'])
    degree=np.zeros(n,np.int64)
    fwd=d['all_from'];rev=d['all_to']
    valid_fwd=np.zeros(n,bool);valid_rev=np.zeros(n,bool)
    valid_fwd[entry]=valid_rev[entry]=True
    for j in range(0,n,10000):
        assert np.array_equal(model.reconstruct_n(j,10000),db[order[j:j+10000]])
        base=np.arange(j,j+10000)
        ns=links[offset[base,None]+np.arange(model.hnsw.nb_neighbors(0))]
        assert np.array_equal((ns>=0).sum(1),d['all_out'][base])
        r,c=np.nonzero(ns>=0);src0=r+j;dst=ns[r,c]
        degree+=np.bincount(dst,minlength=n)
        # For every reachable edge, distance at target <= source + 1; every nonroot needs equality on some edge.
        for a,b,dist,valid in [(src0,dst,fwd,valid_fwd),(dst,src0,rev,valid_rev)]:
            x=dist[a];y=dist[b]
            assert np.all((x<0)|((y>=0)&(y<=x+1)))
            valid[b[(x>=0)&(x+1==y)]]=True
    assert np.array_equal(degree,d['all_in'])
    assert np.array_equal(fwd>=0,valid_fwd) and np.array_equal(rev>=0,valid_rev)
    assert not fwd[entry] and not rev[entry]
    log('PASS graph',k,n,'vectors',int(degree.sum()),'edges',int((fwd<0).sum()),int((rev<0).sum()))
if __name__=='__main__':
    check()
    for k in sys.argv[1]:validate(k)

