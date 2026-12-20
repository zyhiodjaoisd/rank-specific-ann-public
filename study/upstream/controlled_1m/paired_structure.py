"""Degree and directed shortest paths at level zero, in both directions."""
from paired_core import *
assert seed!=11
check()
letter=sys.argv[1]
kind,shuffle,m,c=cfg['conditions'][letter]
meta=read(out/f'{letter}.json')
assert sha(out/f'{letter}.index')==meta['sha']
ix=faiss.read_index(str(out/f'{letter}.index'))
g=ix.hnsw;n=ix.ntotal
assert n==1000000
order=np.load(out/f'{letter}_raw.npz')['order']
inv=np.empty(n,np.int32);inv[order]=np.arange(n)
assert np.array_equal(order[inv],np.arange(n))
e=np.load(out/f'{kind}_exact.npz')
first=e['ids'][:,0];v=inv[first];scores=e['scores']
levels=faiss.vector_to_array(g.levels)
offset=faiss.vector_to_array(g.offsets).astype(np.int64)
edges=faiss.vector_to_array(g.neighbors)
assert hashlib.sha256(edges).hexdigest()==meta['graph_sha']
a=np.empty((n,2*m),np.int32)
indeg=np.zeros(n,np.int64)
for start in range(0,n,25000):
    b=edges[offset[start:start+25000,None]+np.arange(g.nb_neighbors(0))]
    a[start:start+25000]=b
    indeg+=np.bincount(b[b>=0],minlength=n)
outdeg=(a>=0).sum(axis=1)
assert outdeg.sum()==indeg.sum() and a.min()>=-1
entry=g.entry_point
def bfs(src,rev):
    steps=np.full(n,-1,np.int32);steps[src]=0;level=0
    front=np.array([src],int)
    while len(front):
        if rev:
            seen=np.zeros(n+1,bool);seen[front]=True
            nxt=np.zeros(n,bool)
            for j in range(0,n,50000):nxt[j:j+50000]=seen[a[j:j+50000]].any(1)
            front=np.flatnonzero(nxt&(steps<0))
        else:
            nxt=np.zeros(n+1,bool)
            for j in range(0,len(front),50000):nxt[a[front[j:j+50000]]]=True
            front=np.flatnonzero(nxt[:-1]&(steps<0))
        level+=1;steps[front]=level
    assert (steps==0).sum()==1
    return steps
fwd=bfs(entry,False);back=bfs(entry,True)
assert np.all(fwd[a[entry][a[entry]>=0]]<=1)
assert np.all(back[(a==entry).any(axis=1)]==1)
save(out/f'{letter}_graph.npz',rank1=first,position=v,level=levels[v]-1,indegree=indeg[v],outdegree=outdeg[v],entry_id=order[entry],from_entry=fwd[v],to_entry=back[v],margin12=scores[:,0]-scores[:,1],margin15=scores[:,0]-scores[:,4],ip=scores[:,0],all_in=indeg.astype('int32'),all_out=outdeg.astype('int32'),all_level=levels-1,all_from=fwd,all_to=back)
log('GRAPH',letter,'from entry unreachable',int((fwd<0).sum()),'to entry unreachable',int((back<0).sum()))

