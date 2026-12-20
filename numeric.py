"""Replay numerical observations from the numerical package with NumPy. No external directory."""
from pathlib import Path
from collections import defaultdict
import csv,io,json,statistics,math,zipfile
import numpy as np

BASE=Path(__file__).resolve().parent
DATA=BASE/'evidence/tables'
def require(ok,why):
    if not ok:raise ValueError(why)
def read(name):
    path=BASE/'evidence'/name
    if not path.is_file():path=BASE/'study'/name
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def raw(name):
    if name=='upstream/scnet8/menu.json': return (BASE/'evidence/menu.json').read_bytes()
    return (BASE/'study'/name).read_bytes()
def source(name):
    return list(csv.DictReader(io.StringIO(raw(name).decode('utf-8-sig'))))
def equal(a,b,key):
    require(math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-10),(key,a,b))
def stats(a):
    n,g,h,v,e=np.moveaxis(a,-1,0)
    require((a>=0).all() and (h<=np.minimum(n,g)).all() and np.isin(e,[0,100]).all() and (v<=1).all(),'reader fields')
    require(((e==0)|((n==g)&(g==h)&(v==0))).all() and ((e==100)|(n+g>0)).all(),'exact answers')
    return np.where(e==100,100.,np.where(v,0.,200.*h/np.maximum(n+g,1))),e

def reader():
    with np.load(BASE/'evidence/reader-counts.npz',allow_pickle=False) as z:
        require(set(z.files)=={'qwen','gemma','domain','nemo','covers_h'},'reader fields')
        groups=z['domain']
        require(groups.shape==(200,) and np.bincount(groups).tolist()==[187,13],'strata')
        for tag in ('qwen','gemma'):
            require(z[tag].shape==(200,4,5),'four arms')
            a,b,c,d=stats(z[tag])[0].T
            rng=np.random.default_rng(1412)
            ix=np.hstack([rng.choice(t,(10000,len(t))) for t in [np.where(groups==i)[0] for i in (0,1)]])
            for k,v in [('second',d-(b+c)/2),('interaction',d-b-c+a)]:
                r,=[r for r in read('tables/t09/'+tag+'.csv') if r['contrast']==k]
                for field,x in zip(('F1','lo','hi'),(v.mean(),*np.percentile(v[ix].mean(1),[2.5,97.5]))):
                    equal(x,r[field],(tag,k,field))
        flag=z['covers_h']
        require(flag.shape==(58,) and np.bincount(flag).tolist()==[42,16] and z['nemo'].shape==(58,2,5),'nemo pairs')
        metrics=stats(z['nemo'])
        for r in source('checks/transfer/reader.csv'):
            keep={'all':np.ones(58,bool),'H':flag==1,'P':flag==0}[r['complete']]
            h,p=metrics[int(r['metric']=='EM')][keep].astype(float).T
            diff=h-p
            rng=np.random.default_rng(190579)
            boot=np.concatenate([rng.choice(diff,(100,len(diff)),replace=True).mean(1) for _ in range(100)])
            values=(len(h),h.mean(),p.mean(),diff.mean(),*np.percentile(boot,[2.5,97.5]),(diff>0).sum(),(diff<0).sum(),(diff==0).sum())
            for k,val in zip('n H P gap lo hi H_better P_better same'.split(),values,strict=True):equal(val,r[k],k)
        h,p=metrics[0].T
        diff=np.where(flag,h-p,p-h)
        require([(diff>0).sum(),(diff<0).sum(),(diff==0).sum()]==[26,1,31],'conditional wins')
    print('PASS 1716 numerical response records, 6 NeMo contrasts and 4 T09 estimates with 10000-draw intervals')

def key(r):
    return int(r['seed']),r['setting'],int(r['workers']),r['mode']
def rep(r):return (*key(r),int(r['rep']))
def check_memory(rows):
    samples=read('tables/scnet8/summary/pss_samples.csv')
    policy=read('tables/scnet8/summary/policy_samples.csv')
    lookup={(rep(r),r['phase']):r for r in samples}
    policies={rep(r):r for r in policy}
    require(len(samples)==len(lookup)==2469 and len(policy)==len(policies)==823,'memory samples')
    groups=defaultdict(list)
    for r in rows:
        a,b,c=[lookup[rep(r),p] for p in ('spawn','warm','end')]
        equal(max(float(x['group_PSS_MiB']) for x in (a,b,c)),r['group_pss_MiB'],'PSS')
        equal(float(c['private_dirty_MiB'])-float(b['private_dirty_MiB']),r['private_growth_MiB'],'private')
        equal(policies[rep(r)]['major_faults'],r['joint_major_faults'],'faults')
        groups[r['seed'],a['group']].append(r)
    memory=read('tables/scnet8/summary/memory.csv')
    require(len(memory)==len(groups)==20,'resident groups')
    for r in memory:
        g=groups[r['seed'],r['resident_group']]
        for name,k in [('sampled_group_PSS_MiB','group_pss_MiB'),('largest_private_growth_MiB','private_growth_MiB'),('child_max_RSS_MiB','child_max_RSS_MiB')]:
            equal(r[name],max(float(t[k]) for t in g),name)
    print('PASS 2469 memory snapshots, 823 fault records, and sampled maxima for 20 resident groups')

def service():
    with np.load(BASE/'evidence/requests.npz',allow_pickle=False) as z:
        require(set(z.files)=={'stage','ratio','code'},'service fields')
        stage,ratio,code=[z[k] for k in ('stage','ratio','code')]
    require(stage.shape==(823,2358,4) and code.shape==(58,2358) and ratio.shape==(58,2358,5),'measurement shapes')
    require((stage>=0).all() and (stage[:,:,1:3]>0).all() and np.isfinite(ratio).all() and (ratio>=1-1e-8).all() and code.max()<=127,'service range')
    rounds=read('rounds.csv')
    check_memory(rounds)
    pairs={(rep(r),r['pool']):r for r in rounds}
    require(len(rounds)==len(pairs)==1646,'round IDs')
    order=sorted(set(rep(r) for r in rounds))
    lookup={k:i for i,k in enumerate(sorted(set(x[:2] for x in order)))}
    require(len(lookup)==58,'lookup')
    hist=defaultdict(list)
    stage_pairs=defaultdict(list)
    schedule=json.loads(raw('upstream/scnet8/menu.json'))['schedule']
    pools={'cal':slice(358),'holdout':slice(358,None)}
    for key0,clock in zip(order,stage,strict=True):
        s,name,w,mode,repeat=key0
        lanes=w//(2 if mode=='split' else 1)
        rng=np.random.default_rng(schedule+repeat)
        for pool,sl in pools.items():
            r=pairs.pop((key0,pool))
            a=clock[sl]
            start,ann,expand,lane=a.T
            end=ann+expand
            require(start.min()==0 and len(a)==int(r['queries']) and set(lane)==set(range(lanes)),'lane or pool')
            for i in range(lanes):
                j=np.flatnonzero(lane==i)
                j=j[np.argsort(start[j])]
                require((np.diff(start[j])>=end[j[:-1]]).all(),'overlapping worker')
            for prefix,x in [('ann_',ann),('',end),('expand_',expand)]:
                if prefix!='expand_':equal(np.median(x)*1e-6,r[prefix+'p50_ms'],prefix+'median')
                equal(np.quantile(x,.95)*1e-6,r[prefix+'p95_ms'],prefix+'p95')
            equal(len(a)*1e9/(start+end).max(),r['qps'],'wall QPS')
            hist[key0[:4],pool].append(r)
            sequence=rng.permutation(len(a))
            if pool=='holdout' and s==11 and mode=='serial' and name in ('E256','P48x200','M_C256_P24x100'):
                stage_pairs[name,w].append(a[np.argsort(sequence),1:3])
    require(not pairs and len(hist)==350,'all timing rows')
    stages=read('tables/boundaries/stages.csv')
    require(len(stages)==len(stage_pairs)==12,'stage pairs')
    for r in stages:
        t=np.stack(stage_pairs[r['setting'],int(r['workers'])])*1.e-6
        require(t.shape==(5,2000,2),'5 rounds')
        for k,v in [('search_ms',t[:,:,0]),('expansion_ms',t[:,:,1]),('total_ms',t.sum(2))]:
            equal(round(v.mean(),6),r[k],k)
    tables=[]
    for f,pool in [('calibration','cal'),('operating_points','holdout')]:
        rows=source('checks/scnet8/summary/'+f+'.csv')
        tables.append(rows)
        sl=pools[pool]
        for r in rows:
            runs=hist.pop((key(r),pool))
            i=lookup[key(r)[:2]]
            c=code[i,sl]
            for k,x in [('r1_pct',(c&32)>0),('first_in_five_pct',(c&1)>0),('coverage_pct',(c&64)>0),('r5_pct',(c[:,None]&(1<<np.arange(5)))>0)]:
                equal(round(100*float(x.mean()),7),r[k],k)
            equal((c>=64).sum(),r['full'],'complete')
            equal(np.mean(1./np.mean(ratio[i,sl],axis=1)),r['i5'],'I5')
            equal(max(float(t['group_pss_MiB']) for t in runs),r['sampled_pss_MiB'],'point PSS')
            for k in ('p95_ms','p50_ms','qps','ann_p50_ms','ann_p95_ms','expand_p95_ms'):
                equal(statistics.median(float(t[k]) for t in runs),r[k],k)
    require(not hist,'unmatched operating point')
    print('PASS paired stages for 1940634 requests, 1646 rounds, 350 operating points, 12 stage means')
    crossover(stage_pairs)
    grid=read('tables/scaling/settings.csv')
    require(len(grid)==27,'scaling settings')
    for row in grid:
        values={}
        for w in (1,2,4,8):
            runs=[float(t['ann_p50_ms']) for t in rounds if key(t)==(11,row['setting'],w,'serial') and t['pool']=='holdout']
            require(len(runs)==5,'scaling repeats')
            values[w]=statistics.median(runs)
            require(format(values[w],'.7f')==row['search_p50_ms_w'+str(w)],row['setting'])
        require(format(values[8]/values[1],'.6f')==row['ratio_8_over_1'],'scaling ratio')
    print('PASS 27 scaling settings across four worker counts')
    return rounds,tables,code,lookup


# Same selection and bootstrap rules as tools/boundaries.py in the source snapshot.
def ci(d):
    # Resample unique questions once for all fixed builds, preserving the paired outcomes.
    val,c=np.unique(d,return_counts=True)
    p=np.random.default_rng(190579).multinomial(len(d),c/len(d),size=10000)
    return [round(float(x),4) for x in np.percentile((p@val)*100/len(d),[2.5,97.5])]
def score(a,b):
    diff=a.astype(int)-b.astype(int)
    return dict(wins=int((diff>0).sum()),losses=int((diff<0).sum()),gain=int(diff.sum()))

def table(name,rows):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    ref=source('checks/boundaries/performance.csv') if name=='performance' else read('tables/boundaries/'+name+'.csv')
    got=list(csv.DictReader(io.StringIO(stream.getvalue())))
    require(got==ref,(name,'records differ'))
    print('PASS',name,len(got))

def decisions(repeats,tables,code,lookup):
    raw,held=tables
    lock=json.loads((DATA/'scnet8/summary/selection.lock.json').read_bytes())['choices']
    methods={'Recall5':'r5_pct','Recall1':'r1_pct','FirstInFive':'first_in_five_pct','I5':'i5','Coverage':'full'}
    merge='M_C256_P24x100'
    limits=[(r['budget'],r['limit_ms']) for r in lock if r['rule']=='Recall5' and r['budget']!='MergeP95']
    decisions=[]; stability=[]
    for w in ('1','2','4','8'):
        def keep(r):return r['seed']=='11' and r['workers']==w and r['mode']=='serial'
        cal={r['setting']:r for r in raw if keep(r) and (r['family'] in ['HNSW','PQ'] or r['setting']==merge)}
        assert len(cal)==28
        def res(round_id):
            return {k:{a:statistics.median([float(row[a]) for row in repeats if keep(row) and row['pool']=='cal'
                and row['setting']==k and row['rep']!=str(round_id)]) for a in ['p95_ms','qps']} for k in cal}
        folds=[res(i) for i in range(5)]
        for cost,sgn in [('p95_ms',1),('qps',-1)]:
            budgets=[('break',l) for l in sorted({float(r[cost]) for k,r in cal.items() if k!=merge},reverse=sgn==-1)]
            if cost=='p95_ms':budgets+=limits
            budgets+=[('MergeP95' if cost=='p95_ms' else 'MergeQPS',float(cal[merge][cost]))]
            def pick(cap,metric,times):
                options=[k for k in cal if k!=merge and sgn*(float(times[k][cost])-cap)<=0]
                key=lambda k:(-float(cal[k][metric]),float(times[k]['p95_ms']),k)
                return (min(options,key=key) if options else 'NA'),len(options)
            for tag,cap in budgets:
                for rule,metric in methods.items():
                    name,n=pick(cap,metric,cal)
                    if w=='1' and tag not in ('break','MergeQPS'):
                        orig=next(r for r in lock if r['budget']==tag and r['rule']==rule)
                        assert name==orig['choice'] and n==orig['candidates']
                    rec=dict(workers=w,axis=cost,tag=tag,limit=cap,rule=rule,feasible=n,choice=name)
                    for m in ['r5_pct','r1_pct','first_in_five_pct','i5','full','p95_ms','qps']:
                        rec['cal_'+m]=cal[name][m] if n else 'NA'
                    choices=[pick(t[merge][cost] if tag.startswith('Merge') else cap,metric,t)[0] for t in folds]
                    rec['stable_folds']=choices.count(name)
                    decisions.append(rec)
                    stability.append(dict(workers=w,axis=cost,tag=tag,limit=cap,rule=rule,**{'omit'+str(i):x for i,x in enumerate(choices)}))
    table('choices',decisions);table('omit_round',stability)

    evals={(r['workers'],r['setting']):r for r in held if r['seed']=='11' and r['mode']=='serial'}
    full={};bits={}
    for (seed,name),i in lookup.items():
        if seed!=11:continue
        c=code[i]
        full[name]=c[358:]>=64
        hits=(c[:358,None]&(1<<np.arange(5)))>0
        bits[name]=np.column_stack((hits.sum(1),(c[:358]&32)>0,c[:358]>=64))
    paircache={}
    def pair(name,base):
        if (name,base) not in paircache:
            d=full[name].astype(int)-full[base].astype(int)
            lo,hi=ci(d)
            paircache[name,base]=dict(**score(full[name],full[base]),lo_pp=lo,hi_pp=hi)
        return paircache[name,base]
    scored=[];summ=[]
    for i in range(0,len(decisions),5):
        grp=decisions[i:i+5]
        base=grp[0]['choice']
        if base=='NA':continue
        for row in grp:
            k=row['choice'];w=row['workers'];cost=row['axis']
            r=evals[w,k]
            ok=int((1 if cost=='p95_ms' else -1)*(float(r[cost])-row['limit'])<=0)
            scored.append(dict(**row,eval_full=r['full'],eval_p95=r['p95_ms'],eval_qps=r['qps'],met=ok,vs_R5=base,**pair(k,base)))
    for w in ['1','2','4','8']:
        for axis in ['p95_ms','qps']:
            for rule in methods:
                matches=[r for r in scored if r['workers']==w and r['axis']==axis and r['rule']==rule and r['tag']=='break']
                assert len(matches)==27
                summ.append(dict(workers=w,axis=axis,rule=rule,thresholds=len(matches),
                    differ=sum(r['choice']!=r['vs_R5'] for r in matches),
                    better=sum(r['gain']>0 for r in matches),tie=sum(r['gain']==0 for r in matches),
                    worse=sum(r['gain']<0 for r in matches),violations=sum(1-r['met'] for r in matches)))
    table('performance',scored);table('thresholds',summ)
    # Calibration resampling changes quality scores, holding measured resource costs fixed.
    bs=[]
    for tag in ('4ms','MergeP95'):
        chosen=[r for r in decisions if r['workers']=='8' and r['tag']==tag]
        if not chosen:raise ValueError(tag)
        cap=chosen[0]['limit']
        candidates=sorted([r for r in raw if r['seed']=='11' and r['workers']=='8' and r['family'] in ('PQ','HNSW') and float(r['p95_ms'])<=cap],
            key=lambda r:(float(r['p95_ms']),r['setting']))
        names=[r['setting'] for r in candidates]
        rng=np.random.default_rng(190579)
        weights=rng.multinomial(358,np.ones(358)/358,size=10000).astype('float64')
        for j,rule in enumerate(['Recall5','Recall1','Coverage']):
            m=weights@np.column_stack([bits[k][:,j] for k in names])
            for ix,k in enumerate(names):
                bs.append(dict(tag=tag,rule=rule,setting=k,selected=int((m.argmax(1)==ix).sum()),replicates=len(m)))
    table('resampling',bs)


def legacy():
    with np.load(BASE/'evidence/historical.npz',allow_pickle=False) as z:
        expected=dict(components=(3200,),H=(3200,4),P=(3200,4),first_pool=(800,),tied=(800,),strict=(2000,),supports=(1200,5),hits=(12,1200,5),coverage=(12,1200))
        require(set(z.files)==set(expected),'historical fields')
        for k,shape in expected.items():require(z[k].shape==shape and z[k].dtype==('<i4' if k=='components' else 'bool'),k)
        idx=z['components']
        h,b=z['H'].astype(float),z['P'].astype(float)
        strict,hot,untied=z['strict'],z['first_pool'],~z['tied']
        cov,annot,hits=z['coverage'],z['supports'],z['hits']
    require(idx.min()==0 and idx.max()<3200 and np.array_equal(np.unique(idx),np.arange(idx.max()+1)),'components')
    require(np.array_equal(h[:1200,0],cov[0]) and np.array_equal(b[:1200,0],cov[4]),'base outcomes')
    groups={'orig':np.arange(800),'hotpot':np.flatnonzero(hot),'musique':np.flatnonzero(~hot),'extra':np.arange(800,1200),'orig_no_tie':np.flatnonzero(untied)}
    methods=['H256','H512','H1024','H2048','P24x100','P48x100','P24x200','P48x200','P64x200','P128x400','Exact','Merge']
    for file,count in [('quality',60),('counterfactual',40)]:
        rows=read('tables/'+file+'.csv')
        require(len(rows)==count,file)
        for r in rows:
            u=groups[r['pool']]
            if file=='quality':
                i=methods.index(r['method'])
                x=hits[i,u]
                v=(x&annot[u])
                current,baseline=cov[i,u],cov[4,u]
                for col,val in zip(['n','r5','top1_in5','rank1_gold','gold5'],[len(u),round(float(x.mean()*100),4),x[:,0].sum(),v[:,0].sum(),v.sum()]):equal(r[col],val,col)
            else:
                a={'H256':h,'P24x100':b}[r['index']][u].astype(bool)
                current,baseline=a[:,['base','first','rest','all'].index(r['repair'])],a[:,0]
            for col,val in zip(['complete','gain','loss','net'],[current.sum(),(current&~baseline).sum(),(~current&baseline).sum(),int(current.sum())-int(baseline.sum())]):equal(r[col],val,col)
    splits=[('orig',groups['orig']),('extra',groups['extra']),('2Wiki',1200+np.flatnonzero(strict))]
    influence=[]
    estimates=[]
    for name,ids in splits:
        a=h[ids];c=b[ids];gap=c-a
        require(not gap[:,3].any(),'all-rank repair')
        terms=np.column_stack((gap[:,:3],gap[:,0]-gap[:,1]))
        labels=hot if name=='orig' else np.zeros(len(ids))
        centered=terms*100
        for sub in np.unique(labels):centered[labels==sub]-=centered[labels==sub].mean(axis=0)
        score=np.zeros((idx.max()+1,4))
        np.add.at(score,idx[ids],centered/len(ids))
        influence.append(score)
        for j,k in enumerate(['native','rank1','rank2to5','native_minus_rank1']):
            estimates.append(dict(pool=name,n=len(ids),clusters=len(set(idx[ids])),contrast=k,H=int(a[:,j].sum()) if j<3 else '',P=int(c[:,j].sum()) if j<3 else '',net=int(terms[:,j].sum()),diff=float(terms[:,j].mean()*100)))
    v=np.column_stack(influence)
    se=np.linalg.norm(v,axis=0)
    require(se.min()>0,'standard errors')
    rng=np.random.default_rng(17122026)
    crit=np.quantile(np.concatenate([np.max(np.abs(rng.standard_normal((250,len(v)))@v/se),axis=1) for _ in range(80)]),.95)
    for r,d in zip(estimates,se,strict=True):
        r.update(lo=r['diff']-crit*d,hi=r['diff']+crit*d,crit=crit)
        for k in ['lo','hi','crit','diff']:r[k]=round(r[k],5)
    require([{k:str(v) for k,v in r.items()} for r in estimates]==read('tables/intervals.csv'),'simultaneous intervals')
    print('PASS 60 historical operating rows, 40 repair rows, 12 joint intervals using 20000 cluster multiplier draws')

def crossover(pairs):
    targets=('E256','P48x200')
    data={(k,w):np.stack(pairs[k,w]) for k in targets for w in (1,8)}
    for r in read('tables/scaling/questions.csv'):
        timings={k:(v[:,:,0] if r['stage']=='search' else v.sum(2)) for k,v in data.items()}
        m={k:np.median(x,axis=0) for k,x in timings.items()}
        a,b=targets
        sooner=m[a,1]<m[b,1]
        later=m[a,8]>m[b,8]
        always=(timings[a,1].max(0)<timings[b,1].min(0)) & (timings[a,8].min(0)>timings[b,8].max(0))
        for k,v in zip(('n','H_faster_1','H_slower_8','H_faster_1_slower_8','H_slower_1_faster_8','reverses_for_all_round_choices'),
                       (len(sooner),sooner.sum(),later.sum(),(sooner&later).sum(),(~sooner&~later).sum(),always.sum())):equal(v,r[k],k)
        for k in targets:
            for p in (5,50,95):equal(round(np.percentile(m[k,8]/m[k,1],p),6),r[f'{k}_slowdown_p{p}'],k)
    print('PASS per-question crossover and all-round sensitivity for 2000 questions')

def run():
    if not __debug__:raise RuntimeError('Run without -O')
    legacy()
    reader()
    decisions(*service())
    print('PASS numerical replay. No private logs, inference, cluster or downloads used.')

if __name__=='__main__':
    run()
