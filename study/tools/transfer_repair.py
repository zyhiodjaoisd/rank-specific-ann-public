"""Exploratory offline repair for the two FP32 collections. No learner or index refit."""
import sys
from transfer_common import *
from run_boundaries import rerun,sha
def generate(root,rep,wiki):
    ref=np.load(root/f'{rep}_exact.npz')
    assert sha(root/f'{rep}.npy')==str(ref['vectors'])
    v=np.load(root/f'{rep}.npy',mmap_mode='r')
    if wiki:
        q=v[ref['use']];db=v[3024:]
        off=np.load(root/'off.npy');a=np.memmap(root/'nb.i32','<i4','r')
    else:
        q=v[:3558];db=v[3558:];g=np.load(root/'slice.npz');off=g['off'];a=g['nb']
    class Graph:
        def __getitem__(self,i):return a[off[i]:off[i+1]]
    graph=Graph()
    sel=np.arange(len(q)-2000,len(q))
    both=np.logical_and.reduce([np.min(-np.diff(np.load(root/f'{k}_exact.npz')['scores'],axis=1),1)>1e-12 for k in ['bge','e5']])
    sel=sel[both[sel]]
    e=ref['ids'][sel,:5];y=q[sel];results={'sel':sel}
    for s in SEEDS:
        lib=dict(np.load(root/f'{rep}_{s}.npz'))
        cal={k:int(hits(b,ref['ids'][:358,:5]).sum()) for k,b in zip(menu(),lib['cal'])}
        choices=choose(cal)
        for key in sorted(set(choices['fixed']+choices['high'])):
            x=lib[key][sel];pre=f'{s}_{key}'
            sorted5=np.stack([r[np.argsort(-(db[r]@u))] for r,u in zip(x,y)])
            results[pre+'_order']=sorted5
            assert np.array_equal(np.sort(sorted5,axis=1),np.sort(x,axis=1))
            for which in [1,2,12]:
                ranks={1:[0],2:[1],12:[0,1]}[which]
                target=e[:,ranks]
                ix=np.flatnonzero(~hits(x,target).all(1))
                fixed=lib[key+'_paths'][sel].copy()
                if len(ix):
                    rows=[]
                    for i in ix:
                        required=(set(x[i])&set(e[i]))|set(target[i])
                        row=[k for k in e[i] if k in required]
                        row.extend(k for k in sorted5[i] if k not in required)
                        rows.append(row[:5])
                    rows=np.asarray(rows,dtype='i4')
                    assert hits(rows,target[ix]).all()
                    assert (hits(rows,e[ix])>=hits(x[ix],e[ix])).all()
                    native=rerun(x[ix],y[ix],db,graph,2)
                    assert np.array_equal(fixed[ix],native)
                    fixed[ix]=rerun(rows,y[ix],db,graph,2)
                results[pre+'_'+str(which)]=fixed
        print(root.name,rep,s,'replayed',len(e),flush=True)
    np.savez_compressed(root/f'{rep}_repair.npz',**results)
def report(folder,out):
    rows=[];decomp=[]
    for study in ('enriched','wiki'):
        root=folder if study=='enriched' else folder/'wiki'
        both=np.logical_and.reduce([np.min(-np.diff(np.load(root/f'{k}_exact.npz')['scores'],axis=1),1)>1e-12 for k in ['bge','e5']])
        for rep in ['bge','e5']:
            ref=dict(np.load(root/f'{rep}_exact.npz'))
            r=dict(np.load(root/f'{rep}_repair.npz'))
            ix=r['sel'];e=ref['ids'][ix,:5];g=ref['gold'][ix]
            assert np.array_equal(ix,np.flatnonzero(both&(np.arange(len(both))>=len(both)-2000)))
            vals={'fixed':[],'high':[]}
            for s in SEEDS:
                lib=dict(np.load(root/f'{rep}_{s}.npz'))
                cal={k:int(hits(b,ref['ids'][:358,:5]).sum()) for k,b in zip(menu(),lib['cal'])}
                choices=choose(cal)
                for basis in vals:
                    arrays=[];order=[]
                    for k in choices[basis]:
                        raw=lib[k][ix];v=lib[k+'_paths'][ix]
                        o=r[f'{s}_{k}_order']
                        assert np.array_equal(np.sort(o,axis=1),np.sort(raw,axis=1))
                        order.append(o)
                        c=[complete(v,g)]
                        for key,t in [(1,[0]),(2,[1]),(12,[0,1])]:
                            paths=r[f'{s}_{k}_{key}']
                            unchanged=hits(o,e[:,t]).all(1)
                            assert np.array_equal(paths[unchanged],v[unchanged])
                            c.append(complete(paths,g))
                        arrays.append(np.stack(c).astype('i4'))
                    delta=arrays[0]-arrays[1]
                    vals[basis].append(delta)
                    first=order[0][:,0]==order[1][:,0]
                    second=order[0][:,1]==order[1][:,1]
                    for tag,m in [('different_first',~first),('different_second',first&~second),('same_starts',first&second)]:
                        a=delta[0,m]
                        decomp.append(dict(study=study,encoder=rep,basis=basis,seed=s,category=tag,n=m.sum(),H_only=(a>0).sum(),P_only=(a<0).sum(),net=a.sum()))
            for basis,a in vals.items():
                gap=np.array(a)
                for k,name in enumerate(['native','rank1','rank2','both']):
                    d=gap[:,k,:]
                    diff=d.mean(0)*100
                    lo,hi=interval(diff)
                    rows.append(dict(study=study,encoder=rep,basis=basis,repair=name,n=len(ix),
                        gap=' '.join(map(str,d.sum(1))),total=d.sum(),pp=round(diff.mean(),5),lo=round(lo,5),hi=round(hi,5)))
    table(out/'repairs.csv',rows);table(out/'starts.csv',decomp)
    print('PASS',len(rows),'repair summaries and',len(decomp),'start counts')
if __name__=='__main__':
    for d in [W/'wiki',W]:
        for rep in ('e5','bge'):generate(d,rep,d!=W)
    (W/'summary').mkdir(exist_ok=True)
    report(W,W/'summary')
