"""Fixed two-hop title expansion. Never uses support labels to choose candidates."""
from paired_core import *
check()
sys.path.insert(0,str(kit/'live'))
from titles import title_graph
from path_expand import expand
kind=sys.argv[1]
db,q=dbq(kind)
exact=np.load(out/f'{kind}_exact.npz')
first=exact['ids'][:,0]
assert len(q)==len(first)==3558
jobs=sys.argv[2:]
assert all(x in ('pq','E_low') or cfg['conditions'][x][0]==kind for x in jobs)
g=title_graph(root/'ae_v51/staging')
log('titles ready',kind)
for label in jobs:
    tag=kind+'_pq' if label=='pq' else label
    pq=label=='pq'
    f=out/(tag+'.npz' if pq else tag+'_raw.npz')
    x=dict(np.load(f))
    methods=[k for k in x if k.startswith('P' if pq else 'H')]
    store={}
    for k in methods:
        raw=x[k];ids=raw[:,:5].copy() if pq else x['seeds'+k[1:]]
        assert raw.shape==(3558,15) and ids.shape==(3558,5)
        assert np.all(np.diff(np.sort(ids),axis=1)>0)
        restored=ids.copy()
        paths=np.full((2,len(ids),15),-1,np.int32)
        for i,(r,v) in enumerate(zip(ids,q)):
            def path(a):return expand(a,v,2,g,db)[0][:15]
            orig=path(r)
            paths[0,i,:len(orig)]=orig
            if first[i] in r:
                paths[1,i]=paths[0,i]
            else:
                # Exact first plus the best four full inner products. Stable ties keep native order.
                restored[i,0]=first[i];restored[i,1:]=r[np.argsort(-(db[r]@v),kind='stable')[:4]]
                fix=path(restored[i]);paths[1,i,:len(fix)]=fix
        assert np.all((restored==first[:,None]).any(1))
        if kind=='mixed' and k=='P24x100':
            hist=np.load(kit/f'sensitivity/main_{seed}.npz');prior=dict(rd=hist['raw'],rg=hist['graph'])
            mask=(prior['rd'][:,:5]==ids[358:1558]).all(1)
            assert np.array_equal(prior['rg'][mask],paths[0,358:1558][mask])
        store[k+'_paths']=paths;store[k+'_ids']=ids;store[k+'_fix']=restored
        store[k+'_direct']=raw
        log('expanded',tag,k)
    save(out/(tag+'_eval.npz'),**store)
log('PASS',kind,jobs)

