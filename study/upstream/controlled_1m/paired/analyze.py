"""Standalone NumPy analysis of the frozen build traces. Outputs aggregated tables and paired vectors."""
from pathlib import Path
import csv,sys,json,itertools
import numpy as np
d=Path(__file__).resolve().parent
p=d.parent
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
cfg=read(p/'config.json')
seeds=list(map(int,sys.argv[1:])) or cfg['seeds']
assert seeds==cfg['seeds'][:len(seeds)] and seeds
target=d/('tables' if len(seeds)==3 else 'interim')
target.mkdir(exist_ok=True)
def write(name,rows):
    assert len(rows)>0
    f=target/(name+'.csv')
    with f.with_suffix('.stage').open('w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    f.with_suffix('.stage').replace(f)
def hits(a,b):return (a[:,:,None]==b[:,None,:]).any(1)
def ct(x):return int(np.count_nonzero(x))
def med(x):return float(np.median(x)) if len(x) else 'NA'
def dec(x):return round(float(x),6)
def truth(a):return ((gold<0)|hits(a,gold)).all(1)
def fraction(c,n):return dec(100*c/n) if n else 'NA'
def audit_tag(x):return dict(seed=s,arm=arm,basis=x)
def names(t):
    ef,n,k=t
    return f'H{ef}',f'P{n}x{k}'
gold=np.load(p/'gold.npy')
ix=np.arange(3558)
domains=np.array([r[0] for r in read(p/'rows.json')])
pools=dict(cal=ix<358,original=(ix>=358)&(ix<1158),additional=(ix>=1158)&(ix<1558),holdout=ix>=1558)
assert [ct(v) for v in pools.values()]==cfg['splits']
for domain in ('hotpot','musique'):pools['original_'+domain]=pools['original']&(domains==domain)
hold=pools['holdout']
bands={'low':(900,930),'mid':(940,960),'high':(965,985)}
anchors={'D':{'anchor93':(128,48,100)},'E':{'anchor96':(128,64,200),'anchor98':(256,128,400)}}
low=[16,24,32,48,64,96]
base=cfg['h_ef']
P=cfg['pq_menu']
N=1790
def choose(hmenu,bounds,basis):
    lo,hi=bounds
    ranked=[]
    for ef,(a,k) in itertools.product(hmenu,P):
        H,R=names((ef,a,k))
        h,t=cal[H],cal[R]
        ok=min(h,t)*1000>=lo*N and max(h,t)*1000<=hi*N and abs(h-t)*100<=N
        candidates.append(dict(**audit_tag(basis),H=H,P=R,H_hits=h,P_hits=t,denom=N,cal_gap=dec(100*(h-t)/N),eligible=int(ok)))
        if ok:ranked.append((abs(h-t),abs(1000*(h+t)-(lo+hi)*N),ef,a,k))
    val=min(ranked)[2:] if ranked else None
    H,R=names(val) if val else ('NA','NA')
    matches.append(dict(**audit_tag(basis),candidates=len(ranked),H=H,P=R,H_cal=fraction(cal[H],N) if val else 'NA',P_cal=fraction(cal[R],N) if val else 'NA',cal_gap=dec(100*(cal[H]-cal[R])/N) if val else 'NA'))
    return val
ops=[];candidates=[];matches=[];cost=[];pairs=[];positions=[];mech=[];degree=[];chain=[];vectors={};trace={}
def vec(u,g,y,f):return np.column_stack([u.sum(1),g,y,f]).astype(np.int8)
def diffs(V,W):return (V-W)[hold]
def logvector(key,val):
    assert val.shape==(2000,4)
    vectors.setdefault(key,{})[s]=val
def buildcost(f,label):
    m=read(f)
    cost.append(dict(seed=s,index=label,build_s=dec(m['build_s']),peak_MiB=dec(m['peak_build_rss_bytes']/2**20),index_bytes=m['bytes'],order_sha=m.get('order_sha',''),level_sha=m.get('level_sha',''),train_sha=m.get('train_sha',''),index_sha=m['sha'],overlap_possible=int(s==11)))
for s in seeds:
    sub=d/f's{s}';src=p/'seed11' if s==11 else sub
    posting=dict(np.load(sub/'posting.npz')) if (sub/'posting.npz').exists() else None
    if len(seeds)==3:assert posting is not None
    for mode in ('mixed','fp32'):buildcost(src/f'{mode}_pq.json',mode+'_pq')
    prev=None
    for arm,(kind,shuffle,m,c) in cfg['conditions'].items():
        buildcost(src/f'{arm}.json',arm)
        T=np.load(sub/f'{kind}_exact.npz')
        exact=T['ids'][:,:5];tie=(-np.diff(T['scores'][:,:6],axis=1)<=cfg['eps']).any(1)
        ann=hits(gold,exact)
        pools2={**pools,**{name+'_strict':A&~tie for name,A in pools.items()}}
        x=dict(np.load(src/f'{arm}_eval.npz'));x.update(np.load(src/f'{kind}_pq_eval.npz'))
        hs=(low if arm=='E' else [])+base
        if arm=='E':x.update(np.load(sub/'E_low_eval.npz'))
        by={};cal={};stats={}
        for name in [f'H{i}' for i in hs]+[f'P{i}x{k}' for i,k in P]:
            r=x[name+'_ids'];paths=x[name+'_paths'];direct=x[name+'_direct']
            assert r.shape==(3558,5) and np.all(np.diff(np.sort(r,axis=1),axis=1)>0)
            u=hits(r,exact);first=u[:,0];g=first&ann[:,0]
            assert np.array_equal(paths[0,first],paths[1,first])
            assert (x[name+'_fix']==exact[:,0,None]).any(1).all()
            y=truth(paths[0]);f=truth(paths[1]);raw=truth(direct)
            by[name]=u,g,y,f
            cal[name]=ct(u[:358])
            for pool,A in pools2.items():
                n=ct(A)
                row=dict(seed=s,arm=arm if name[0]=='H' else kind,pool=pool,setting=name,n=n,ties=ct(A&tie),correct5=ct(u[A]),r5=fraction(ct(u[A]),5*n),r1_in5=ct(A&first),eligible1=ct(A&ann[:,0]),gold1=ct(A&g),gold5=ct(u[A]&ann[A]),direct15=ct(A&raw),complete=ct(A&y),restored=ct(A&f),restore_gain=ct(A&f&~y),restore_loss=ct(A&y&~f),prefix_diff=ct(A&(direct[:,:5]!=r).any(1)))
                assert row['complete']+row['restore_gain']-row['restore_loss']==row['restored']
                if name[0]=='H' or arm in ('A','B'):ops.append(row)
                stats[pool,name]=row
        chosen={'fixed':cfg['fixed_pair'],'original90':choose(base,bands['low'],'original90')}
        chosen.update({k:choose(hs,v,k) for k,v in bands.items()})
        chosen.update(anchors.get(arm,{}))
        h256=vec(*by['H256'])
        if prev is not None:
            change=diffs(h256,prev)
            label=chr(ord(arm)-1)+'_to_'+arm
            logvector((label,'H256'),change)
            chain.append(dict(seed=s,step=label,R5_pp=dec(change[:,0].sum()/100),gold1=int(change[:,1].sum()),full=int(change[:,2].sum()),restored=int(change[:,3].sum())))
        prev=h256
        graph=np.load(src/f'{arm}_graph.npz')
        assert np.array_equal(graph['rank1'],exact[:,0])
        indeg=graph['indegree']
        if arm in ('D','E') and posting:
            order=np.load(src/f'{arm}_raw.npz')['order']
            inv=np.empty(len(order),np.int32);inv[order]=np.arange(len(order))
            indeg5=graph['all_in'][inv[exact]]
            assert np.array_equal(indeg5[:,0],indeg) and np.array_equal(posting['gt'],exact)

        for basis,triple in chosen.items():
            if triple is None:continue
            H,R=names(triple)
            hu,hg,hy,hf=by[H];pu,pg,py,pf=by[R]
            tag=dict(**audit_tag(basis),H=H,P=R)
            logvector((arm,basis),diffs(vec(*by[H]),vec(*by[R])))
            trace[f'{s}_{arm}_{basis}']=np.stack([vec(*by[H])[hold],vec(*by[R])[hold]])
            for pool,A in pools2.items():
                a,b=stats[pool,H],stats[pool,R]
                n=ct(A)
                gap=a['correct5']-b['correct5']
                band=bands.get(basis,bands['low'] if basis=='original90' else None)
                inside=int(min(a['correct5'],b['correct5'])*1000>=band[0]*n*5 and max(a['correct5'],b['correct5'])*1000<=band[1]*n*5) if band else 'NA'
                pairs.append(dict(**tag,pool=pool,n=n,H_cal=fraction(cal[H],N),P_cal=fraction(cal[R],N),cal_gap=fraction(cal[H]-cal[R],N),H_R5=a['r5'],P_R5=b['r5'],R5_gap=fraction(gap,n*5),gap_gt_1=int(abs(gap)*100>n*5),in_band=inside,eligible1=a['eligible1'],H_first=a['gold1'],P_first=b['gold1'],first_gap=a['gold1']-b['gold1'],H_full=a['complete'],P_full=b['complete'],full_gap=a['complete']-b['complete'],full_pp=fraction(a['complete']-b['complete'],n),H_only=ct(A&hy&~py),P_only=ct(A&py&~hy),H_fix=a['restored'],P_fix=b['restored'],fix_gap=a['restored']-b['restored'],first_Honly=ct(A&hg&~pg),first_Ponly=ct(A&pg&~hg),fix_Honly=ct(A&hf&~pf),fix_Ponly=ct(A&pf&~hf)))
                net=0
                for r in range(5):
                    ho=A&hu[:,r]&~pu[:,r];po=A&pu[:,r]&~hu[:,r];lab=ann[:,r]
                    diff=ct(ho)-ct(po);net+=diff
                    ad=ct(ho&lab)-ct(po&lab)
                    positions.append(dict(**tag,pool=pool,rank=r+1,n=n,annotated=ct(A&lab),H_only=ct(ho),P_only=ct(po),net=diff,annotated_net=ad,unannotated_net=diff-ad))
                assert net==gap
                po=A&~hg&pg;both=A&hg&pg
                x0,x1=med(indeg[po]),med(indeg[both])
                degree.append(dict(**tag,pool=pool,P_only=ct(po),both=ct(both),median_P_only=x0,median_both=x1,ratio=dec(x0/x1) if ct(po) and ct(both) and x1 else 'NA'))
            if not (arm in ('D','E') and posting):continue
            probe=posting[R+'_scanned'];short=posting[R+'_short']
            assert np.array_equal(pu,posting[R+'_kept'])
            rank=posting['centroid_rank']
            groups={'all':np.ones_like(hu),'both':hu&pu,'H_only':hu&~pu,'P_only':pu&~hu,'neither':~(hu|pu)}
            for group,mask in groups.items():
                for name,pop in [('all',np.ones_like(ann)),('annotated',ann),('unannotated',~ann)]:
                    for ranks in ['1','2','3','4','5','45']:
                        ixr=[int(i)-1 for i in ranks]
                        take=(hold[:,None]&mask&pop)
                        if ranks!='45':take=np.where(np.arange(5)==ixr[0],take,False)
                        else:take=take&(np.arange(5)>=3)
                        n=ct(take);out=ct(take&~probe);drop=ct(take&probe&~short);refine=ct(take&short&~pu);keep=ct(take&pu)
                        assert n==out+drop+refine+keep
                        mech.append(dict(**tag,rank=ranks,population=name,group=group,n=n,median_centroid_rank=med(rank[take]),median_indegree=med(indeg5[take]),outside=out,shortlist_loss=drop,rerank_loss=refine,kept=keep,outside_pct=fraction(out,n)))
    print('evaluated',s,flush=True)
for name,rows in [('operating_points',ops),('matches',matches),('candidates',candidates),('pairs',pairs),('positions',positions),('degree',degree),('ladder',chain),('cost',cost),('mechanism',mech)]:
    if rows:write(name,rows)
np.savez_compressed(target/'holdout.npz',**trace)
# Reproduce every original cell, including the strict sensitivity analysis.
if (p/'results/operating_points.csv').exists():
    def opkey(r):return (r['arm'],r['pool'],r['setting'])
    archive={opkey(r):r for r in ops if r['seed']==11}
    with (p/'results/operating_points.csv').open(encoding='utf-8-sig') as file:
        old=list(csv.DictReader(file))
    for row in old:
        new=archive[opkey(row)]
        for k,v in row.items():
            assert str(new[k])==v or (k=='r5' and abs(new[k]-float(v))<1.e-6),(k,v,new[k])
    print('reproduced',len(old),'archived operating points')
if len(seeds)<3:sys.exit(0)
# Resample question IDs together across methods, ranks and builds. Reuse identical contrasts.
scales=np.array([20.,100.,100.,100.])
eligible={k:np.stack([v[s] for s in seeds]) for k,v in vectors.items() if len(v)==3}
by_query={k:v.sum(0,dtype=np.int16) for k,v in eligible.items()}
unique={v.tobytes():v for v in by_query.values()}
offset={key:j for j,key in enumerate(unique)}
M=np.concatenate(list(unique.values()),axis=1).astype(np.float64)
draws=np.empty((10000,M.shape[1]))
rng=np.random.default_rng(171237)
for j in range(0,len(draws),100):
    ids=rng.integers(0,2000,size=(100,2000))
    weights=np.stack([np.bincount(row,minlength=2000) for row in ids])
    draws[j:j+100]=weights@M/6000
ci=np.percentile(draws,[2.5,97.5],axis=0)
rows=[]
keys=[(arm,k) for arm in 'ABCDE' for k in ['fixed','original90','low','mid','high',*anchors.get(arm,{})]]
keys+=[(a+'_to_'+b,'H256') for a,b in zip('ABCD','BCDE')]
for key in keys:
    V=vectors.get(key,{})
    for i,metric in enumerate(['recall5','gold1','full','restored']):
        effect={s:v[:,i].mean()*scales[i] for s,v in V.items()}
        a=np.array(list(effect.values()))
        tlo=thi=qlo=qhi='NA'
        if len(a)==3:
            delta=4.302652729696142*a.std(ddof=1)/np.sqrt(3)
            tlo,thi=dec(a.mean()-delta),dec(a.mean()+delta)
            m=offset[by_query[key].tobytes()]
            qlo,qhi=map(dec,ci[:,m*4+i]*scales[i])
            assert abs(a.mean()-M[:,m*4+i].mean()/3*scales[i])<1e-8
        rows.append(dict(arm=key[0],basis=key[1],metric=metric,available=len(a),**{'s'+str(s):dec(effect[s]) if s in effect else 'NA' for s in seeds},negative=ct(a<0),zero=ct(a==0),positive=ct(a>0),mean_available=dec(a.mean()) if len(a) else 'NA',min=dec(a.min()) if len(a) else 'NA',max=dec(a.max()) if len(a) else 'NA',seed_t_lo=tlo,seed_t_hi=thi,question_lo=qlo,question_hi=qhi))
write('intervals_pp',rows)
print('PASS summary',len(ops),len(pairs),len(mech),len(rows))
