"""Regenerate the transfer tables from calibrated memberships and actual path IDs."""
import collections,sys
from transfer_common import *
def cluster_interval(labels,diff):
    # Treat transitive shared-support components as resampling units, retaining question weights.
    tag=np.arange(len(labels));first={}
    for i,r in enumerate(labels):
        for k in r[r>=0]:
            j=first.setdefault(int(k),i)
            if tag[j]!=tag[i]:tag[tag==tag[j]]=tag[i]
    _,ids,size=np.unique(tag,return_inverse=True,return_counts=True)
    if size.max()==1:
        return len(size),1,*interval(diff)
    totals=np.bincount(ids,weights=diff)
    rng=np.random.default_rng(190579)
    dist=[]
    for _ in range(100):
        sample=rng.integers(0,len(size),size=(100,len(size)))
        dist.append(totals[sample].sum(1)/size[sample].sum(1))
    return len(size),int(size.max()),*np.percentile(np.concatenate(dist),[2.5,97.5])
def evaluate(folder,out,studies=('enriched','wiki')):
    individual=[];matching=[];summary=[];collisions=[]
    for study in studies:
        root=folder if study=='enriched' else folder/'wiki'
        z={r:dict(np.load(root/(r+'_exact.npz'))) for r in ('bge','e5')}
        orig=z['bge']
        for k in ['source','gold','mu']:
            assert np.array_equal(z['e5'][k],orig[k])
        wiki=study=='wiki'
        n=2358 if wiki else 3558
        g=orig['gold']
        assert g.shape==(n,15) and g.max()<len(orig['source']) and (g>=0).sum(1).min()>=2
        strict={k:(-np.diff(t['scores'],axis=1)>1e-12).all(1) for k,t in z.items()}
        shared=strict['bge']&strict['e5']
        ev=np.arange(n-2000,n)
        if wiki:
            cand=np.flatnonzero(np.logical_and.reduce([(-np.diff(t['cal_scores'],axis=1)>1e-12).all(1) for t in z.values()]))
            assert shared[:358].all() and np.array_equal(orig['use'][:358],cand[:358])
            assert np.array_equal(orig['use'][358:],np.arange(1024,3024))
            assert set(g[358:].ravel()).intersection(g[:358].ravel())=={-1}
            assert np.array_equal(orig['question_hash'],z['e5']['question_hash'])
        for r,t in z.items():
            assert t['ids'].shape==(n,6) and (np.diff(t['scores'],axis=1)<=0).all()
            bad=-np.diff(t['scores'][ev],axis=1)<=1e-12
            collisions.append(dict(study=study,encoder=r,total=len(ev),ties=int((~strict[r][ev]).sum()),
                same_token_ties=int((bad&t['same'][ev]).any(1).sum()) if wiki else 'NA',
                joint_strict=int(shared[ev].sum()),common_ties=int((~(strict['bge']|strict['e5']))[ev].sum()),
                candidates_passing=len(cand) if wiki else 'NA'))
        pools={'all':ev,'strict':ev[shared[ev]]}
        if not wiki:
            assert len(orig['mu'])==282
            pools['musique']=orig['mu']
        for rep in ('bge','e5'):
            exact=z[rep]['ids'][:,:5]
            bags=collections.defaultdict(list)
            for s in SEEDS:
                ix=dict(np.load(root/f'{rep}_{s}.npz'))
                assert np.array_equal(ix['order'],np.random.default_rng(17120000+s).permutation(len(orig['source'])))
                assert np.array_equal(ix['train'],np.sort(np.random.default_rng(s).choice(len(orig['source']),32768,replace=False)))
                assert ix['cal'].shape==(41,358,5)
                cal={k:int(hits(c,exact[:358]).sum()) for k,c in zip(menu(),ix['cal'],strict=True)}
                for band,pair in choose(cal).items():
                    row=dict(study=study,encoder=rep,seed=s,band=band)
                    if not pair:
                        matching.append(dict(**row,H='NA',P='NA',H_hits='NA',P_hits='NA'))
                        continue
                    a,b=pair
                    matching.append(dict(**row,H=a,P=b,H_hits=cal[a],P_hits=cal[b]))
                    v=[]
                    for k in pair:
                        x=ix[k];y=ix[k+'_paths']
                        assert x.shape==(n,5) and y.shape==(n,15)
                        assert x.min()>=0 and y.min()>=-1 and max(x.max(),y.max())<len(orig['source'])
                        assert np.array_equal(x[:358],ix['cal'][menu().index(k)])
                        assert np.all(np.diff(np.sort(x,axis=1),axis=1)>0)
                        v.append(np.column_stack((hits(x,exact),complete(y,g))).astype('i4'))
                    for pool,sel in pools.items():
                        h,p=(x[sel] for x in v)
                        d=h-p
                        individual.append(dict(**row,pool=pool,n=len(sel),H=a,P=b,H_hits=h[:,:5].sum(),P_hits=p[:,:5].sum(),H_full=h[:,5].sum(),P_full=p[:,5].sum(),
                            H_R1_hits=(ix[a][sel,0]==exact[sel,0]).sum(),P_R1_hits=(ix[b][sel,0]==exact[sel,0]).sum(),
                            H_only=(d[:,5]>0).sum(),P_only=(d[:,5]<0).sum(),gap=d[:,5].sum(),**{'d'+str(i+1):t for i,t in enumerate(d[:,:5].sum(0))}))
                        bags[band,pool].append((h,p))
            for (band,pool),bag in bags.items():
                h,p=(np.stack(x) for x in zip(*bag))
                d=h-p
                diff=d[:,:,5].mean(0)*100
                lo,hi=interval(diff)
                groups,largest,clo,chi=cluster_interval(g[pools[pool]],diff)
                rlo,rhi=interval(d[:,:,:5].mean((0,2))*100)
                flo,fhi=interval(d[:,:,0].mean(0)*100)
                def pc(x):return round(100*x.mean(),5)
                summary.append(dict(study=study,encoder=rep,band=band,pool=pool,n=len(diff),builds=len(bag),
                    H_R5=pc(h[:,:,:5]),P_R5=pc(p[:,:,:5]),R5_lo=round(rlo,5),R5_hi=round(rhi,5),
                    first_lo=round(flo,5),first_hi=round(fhi,5),H_first=pc(h[:,:,0]),P_first=pc(p[:,:,0]),
                    H_C=pc(h[:,:,5]),P_C=pc(p[:,:,5]),pp=round(diff.mean(),5),lo=round(lo,5),hi=round(hi,5),
                    groups=groups,max_group=largest,cluster_lo=round(clo,5),cluster_hi=round(chi,5),
                    gaps=' '.join(map(str,d[:,:,5].sum(1))),rank_delta=' '.join(map(str,d[:,:,:5].sum((0,1))))))
    for name,vals in [('matching',matching),('by_seed',individual),('summary',summary),('ties',collisions)]:
        table(out/(name+'.csv'),vals)
    print('PASS',len(matching),'choices including missing,',len(individual),'measured pool contrasts')
if __name__=='__main__':
    out=W/'summary';out.mkdir(exist_ok=True,parents=True)
    evaluate(W,out,sys.argv[1:] or ('enriched','wiki'))
