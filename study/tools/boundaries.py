"""Post-review analyses. Reads only the shipped traces and the paired replay data."""
import numpy as np
from pathlib import Path
import csv,json,statistics,sys,math
from collections import Counter
R=Path(__file__).resolve().parents[1]
A=R/'work/paired'
S=R/'checks/scnet8/summary'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(name,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def truth(a,g):return ((g<0)|(a[:,:,None]==g[:,None,:]).any(1)).all(1)
def hit(a,e):return (a[:,:,None]==e[:,None,:]).any(1)
def ci(d):
    # Resample unique questions once for all fixed builds, preserving the paired outcomes.
    val,c=np.unique(d,return_counts=True)
    p=np.random.default_rng(190579).multinomial(len(d),c/len(d),size=10000)
    return [round(float(x),4) for x in np.percentile((p@val)*100/len(d),[2.5,97.5])]
def score(a,b):
    diff=a.astype(int)-b.astype(int)
    return dict(wins=int((diff>0).sum()),losses=int((diff<0).sum()),gain=int(diff.sum()))
def js(p):return json.loads(p.read_text('utf-8-sig'))
def traces(seed):
    d=A/('seed11' if seed==11 else 'paired/s'+str(seed))
    e=np.load(A/f'paired/s{seed}/fp32_exact.npz')['ids'][:,:5]
    h=np.load(d/'E_eval.npz')
    p=np.load(d/'fp32_pq_eval.npz')
    return e,h,p
def service():
    methods={'Recall5':'r5_pct','Recall1':'r1_pct','FirstInFive':'first_in_five_pct','I5':'i5','Coverage':'full'}
    merge='M_C256_P24x100'
    raw=read(S/'calibration.csv')
    lock=js(S/'selection.lock.json')['choices']
    repeats=read(S/'rounds.csv')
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
    # The held-out pool is opened only after all calibration choices have been recorded.
    evals={(r['workers'],r['setting']):r for r in read(S/'operating_points.csv') if r['seed']=='11' and r['mode']=='serial'}
    ids=np.load(source/'scnet_ids.npz')
    e=traces(11)[0]
    sel=np.r_[0:358,1558:3558]
    full={}; bits={}
    for name in ids.files:
        vals=ids[name]; masks=hit(vals[:,:5],e[sel])
        y=truth(vals[:,5:],gold[sel])
        full[name]=y[358:]
        bits[name]=np.column_stack((masks[:358].sum(1),vals[:358,0]==e[:358,0],y[:358]))
        for row in [r for r in raw if r['setting']==name and r['seed']=='11']+[evals[w,name] for w in ('1','2','4','8')]:
            sl=slice(0,358) if row['pool']=='cal' else slice(358,None)
            assert int(y[sl].sum())==int(row['full'])
            assert abs(masks[sl].mean()*100-float(row['r5_pct']))<1e-6
            assert abs((vals[sl,0]==e[sel][sl,0]).mean()*100-float(row['r1_pct']))<1e-6
            assert abs(masks[sl,0].mean()*100-float(row['first_in_five_pct']))<1e-6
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
    for r in scored:
        if r['workers']=='8' and r['tag'] not in ('break',) and r['rule'] in ('Recall5','Recall1','Coverage'):
            print(r['tag'],r['rule'],r['choice'],r['stable_folds'],r['eval_full'],r['met'],r['wins'],r['losses'],r['lo_pp'],r['hi_pp'])

def joint():
    result=[]; allq={}; tags=[]
    for s in [11,23,37]:
        e,h,p=traces(s)
        for name,z,k in [('E256',h,'H256'),('P128x400',p,'P128x400')]:
            ids=z[k+'_ids']
            assert np.array_equal(ids,z[k+'_direct'][:,:5])
            allq[s,name]=hit(ids,e)[1558:]
    for name in ['E256','P128x400']:
        for s in [11,23,37,'pooled']:
            a=np.vstack([allq[i,name] for i in [11,23,37]]) if s=='pooled' else allq[s,name]
            for flag in [True,False]:
                m=a[a[:,0]==flag];ct=len(m)
                hist=np.bincount(m.sum(1),minlength=6)
                result.append(dict(seed=s,index=name,first_hit=int(flag),n=ct,
                     any_tail_miss=int((~m[:,1:]).any(1).sum()),miss_all_tail=int((~m[:,1:]).all(1).sum()),
                     **{'hit_r'+str(i+1):int(m[:,i].sum()) for i in range(1,5)},
                     **{'hits_'+str(i):int(j) for i,j in enumerate(hist)}))
            if s=='pooled':
                print(name,'first miss',result[-1])
                print(name,'first hit',result[-2])
        v=np.stack([allq[s,name] for s in [11,23,37]])
        for rep in range(4):
            tags.append(dict(index=name,miss_builds=rep,questions=int((((~v[:,:,0]).sum(0))==rep).sum())))
    table('joint',result);table('recurrence',tags)

def scaling():
    z=np.load(source/'scnet_times.npz')
    rounds=read(S/'rounds.csv')
    rows=[]
    for k in ('E256','P48x200','M_C256_P24x100'):
        for w in [1,2,4,8]:
            a=np.stack([z[f'{k}_{w}_{i}'] for i in range(5)])*1.e-6
            for i,x in enumerate(a):
                one=[r for r in rounds if r['setting']==k and r['seed']=='11' and r['pool']=='holdout' and r['mode']=='serial' and int(r['workers'])==w and int(r['rep'])==i]
                assert len(one)==1
                for v,m in [(x[:,0],'ann_p95_ms'),(x[:,1],'expand_p95_ms'),(x.sum(1),'p95_ms')]:
                    assert math.isclose(np.quantile(v,.95),float(one[0][m]),abs_tol=1e-8)
            rows.append(dict(setting=k,workers=w,requests=10000,search_ms=round(a[:,:,0].mean(),6),
                expansion_ms=round(a[:,:,1].mean(),6),total_ms=round(a.sum(2).mean(),6)))
    table('stages',rows)
def quality():
    data=[];comps=[];probes=[];discord=[]
    idx=np.arange(3558);ds=np.array([x[0] for x in js(A/'rows.json')])
    pools={'holdout':idx>=1558,'extra':(idx>=1158)&(idx<1558)}
    for dom in ('hotpot','musique'):pools[dom]=(idx>=358)&(idx<1158)&(ds==dom)
    assert [int(m.sum()) for m in pools.values()]==[2000,400,518,282]
    D={}
    def add(seed,target,key,x,y):
        mask=pools[target]
        d=(x.astype(int)-y.astype(int))[mask]
        D.setdefault((target,key),[]).append(d)
        data.append(dict(seed=seed,pool=target,condition=key,n=int(mask.sum()),
            H=int(x[mask].sum()),other=int(y[mask].sum()),**score(x[mask],y[mask])))
    for seed in [11,23,37]:
        e,h,p=traces(seed)
        H=h['H256_ids']
        hv=truth(h['H256_paths'][0],gold)
        pv=truth(p['P128x400_paths'][0],gold)
        for i in np.where((hv!=pv)&pools['holdout'])[0]:
            discord.append(dict(seed=seed,holdout_row=int(i-1558),H=int(hv[i]),P=int(pv[i])))
        w=np.load(source/f'width{seed}H.npz')
        r=np.load(source/f'width{seed}P.npz')
        assert np.array_equal(w['k5_s2'],h['H256_paths'][0]) and np.array_equal(r['k5_s2'],p['P128x400_paths'][0])
        for tag in ['native5','direct15']+[f'k{k}_s{b}' for k in (5,15) for b in (1,2,3,5)]:
            if tag=='native5':u,v=H,p['P128x400_ids']
            elif tag=='direct15':u,v=h['H256_direct'],p['P128x400_direct']
            else:u,v=w[tag],r[tag]
            x,y=truth(u,gold),truth(v,gold)
            for key in pools:add(seed,key,tag,x,y)
        z=np.load(source/f'flat{seed}.npz')
        def matched(a):return int(hit(a[:358],e[:358]).sum())
        m=matched(H)
        cal={k:matched(z[k]) for k in ['F24','F48','F64','F96','F128']}
        eligible=[(abs(m-v),int(k[1:]),k) for k,v in cal.items()
              if 965*1790<=1000*min(m,v) and 1000*max(m,v)<=985*1790 and 100*abs(m-v)<=1790]
        match=min(eligible)[2] if eligible else None
        for name,v in cal.items():
            mask=pools['holdout']
            t=hit(z[name][mask],e[mask])
            u=hit(H[mask],e[mask])
            used=name in ('F128',match)
            probes.append(dict(seed=seed,setting=name,cal_H=m,cal_F=v,match=int(name==match),
                eval_H=int(u.sum()),eval_F=int(t.sum()),first_H=int(u[:,0].sum()),first_F=int(t[:,0].sum()),
                full_H=int(hv[mask].sum()),full_F=int(truth(z[name+'_paths'],gold)[mask].sum()) if used else 'NA'))
            if used:
                fy=truth(z[name+'_paths'],gold)
                for key in pools:
                    if name==match:add(seed,key,'flat_matched',hv,fy)
                    if name=='F128':add(seed,key,'flat128',hv,fy)
    for k,ref in [(5,'native5'),(15,'direct15')]:
        D['holdout',f'expansion_change_{k}']=np.stack(D['holdout',f'k{k}_s2'])-np.stack(D['holdout',ref])
    for (pool,k),vec in D.items():
        d=np.stack(vec)
        avg=d.mean(0)
        l,h=ci(avg) if pool=='holdout' and len(vec)==3 else ('NA','NA')
        comps.append(dict(pool=pool,condition=k,builds=len(vec),n=len(avg),gaps=' '.join(map(str,d.sum(1))),
                    pp=round(avg.mean()*100,5),lo_pp=l,hi_pp=h))
    table('individual_builds',data);table('coverage',comps);table('flat',probes);table('disagreements',discord)
    for v in comps:
        if v['pool']=='holdout' or v['condition']=='k5_s2':print(v['pool'],v['condition'],v['gaps'],v['pp'],v['lo_pp'],v['hi_pp'])
    for v in probes:
        if v['match']:print(v)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use normal Python')
    source=Path(sys.argv[1]) if len(sys.argv)>1 else R/'checks/boundaries'
    out=Path(sys.argv[2]) if len(sys.argv)>2 else R/'work/boundary-summary'
    out.mkdir(exist_ok=True,parents=True)
    gold=np.load(A/'gold.npy')
    service()
    joint()
    scaling()
    if '--service-only' not in sys.argv:quality()
