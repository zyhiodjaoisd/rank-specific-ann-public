"""Independent set-based quality checks and calibration-only replay."""
import numpy as np, math, csv, hashlib,json,sys
from pathlib import Path
from statistics import median
r=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve();t=out/'summary'
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def rows(name):
    with (t/(name+'.csv')).open(encoding='utf8') as h:return list(csv.DictReader(h))
def digest(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
assert __debug__
audit=read(t/'audit.json')
for name,h in audit['summary_sha'].items():assert digest(t/name)==h
assert digest(t/'calibration.csv')==audit['calibration_sha'] and digest(t/'selection.lock.json')==audit['choice_sha']
raw=read(t/'selection.lock.json')
assert len(raw['choices'])==64
g=np.load(r/'data/gold.npy')[np.r_[0:358,1558:3558]]
q=np.load(r/'data/fp32_q.npy')[np.r_[0:358,1558:3558]]
exact=np.load(r/'data/exact.npy')
truth=[set(x[x>=0]) for x in g]
def key(a):return int(a['seed']),a['setting'],int(a['workers']),a['mode']
summary={(key(a),a['pool']):a for name in ['calibration','operating_points'] for a in rows(name)}
def check95(v):
    x=sorted(v);i=(len(x)-1)*.95;j=int(i)
    return (x[j]+(i-j)*(x[j+1]-x[j]))/1e6
observed={};times={};lats={}
for f in sorted(out.glob('*/done.json')):
    for row in read(f)['rows']:
        k=key(row)
        path=f.parent/row['trace']
        assert digest(path)==row['sha']
        a=np.load(path)
        assert sorted(a[:,0].tolist())==list(range(2358))
        a=a[a[:,0].argsort()]
        ids=a[:,5:]
        assert np.array_equal(observed.setdefault(k[:2],ids),ids)
        for pool,sl in [('cal',slice(358)),('holdout',slice(358,None))]:
            v=a[sl,3]-a[sl,1]
            times.setdefault((k,pool),[]).append(check95(v))
            if k[0]==11 and k[2]==1 and pool=='holdout':
                lats.setdefault(k[1],[]).extend(v)
assert set(times)==set(summary)
for e,series in times.items():
    assert math.isclose(median(series),float(summary[e]['p95_ms']),abs_tol=1e-9)
for (s,n),ids in observed.items():
    for pool,sl in [('cal',slice(358)),('holdout',slice(358,None))]:
        z=summary[(s,n,1,'serial'),pool]
        top=ids[sl,:5]
        h=sum(len(set(x)&set(y)) for x,y in zip(top,exact[sl]))
        ok=sum(y<=set(x) for x,y in zip(ids[sl,5:],truth[sl]))
        one=sum(int(x[0]==y[0]) for x,y in zip(top,exact[sl]))
        assert int(z['full'])==ok
        assert abs(h*20/len(top)-float(z['r5_pct']))<1e-6
        assert abs(one*100/len(top)-float(z['r1_pct']))<1e-6
        assert len(top)==int(z['queries'])
for (k,pool),a in summary.items():
    for name in ['full','r5_pct','r1_pct','first_in_five_pct','i5']:
        assert a[name]==summary[(k[0],k[1],1,'serial'),pool][name]
db_path=(r/read(r/'local_paths.json')['docs.npy']) if (r/'local_paths.json').exists() else (r/'data/docs.npy')
db=np.load(db_path)
def per_item(x):
    return np.sort(1.-np.sum(db[x].astype(np.float64)*query[:,None,:],axis=-1),axis=1)
for split,sl in [('cal',slice(358)),('holdout',slice(358,None))]:
    query=q[sl].astype(np.float64)
    denom=per_item(exact[sl])
    assert np.min(denom)>0
    for (s,n),ids in observed.items():
        num=per_item(ids[sl,:5])
        check=float(np.mean(5./(num/denom).sum(1)))
        assert abs(check-float(summary[(s,n,1,'serial'),split]['i5']))<1e-11,(s,n,split,check)
for r0 in rows('memory'):
    assert int(r0['vector'])+int(r0['embedded'])==1536000000
    assert int(r0['shared_component_bytes'])==sum(int(r0[k]) for k in ('vector','csr','order','index'))
    if r0['resident_group'][0] in 'CDE':
        assert int(r0['vector'])==0 and int(r0['order'])==8000000
        assert int(r0['legacy_component_bytes'])-int(r0['shared_component_bytes'])==1532000000
for row in rows('linux_builds'):
    assert math.isclose(float(row['build_s']),float(row['train_s'])+float(row['add_s']))
cal=[v for (k,pool),v in summary.items() if pool=='cal' and k[0]==11 and k[2]==1 and k[1]!='Flat']
for d,final in zip(raw['choices'],rows('budget_decisions'),strict=True):
    assert d['choice']==final['choice'] and d['rule']==final['rule']
    rule=d['rule'];cap=d['limit_ms']
    def allowed(z):
        if float(z['p95_ms'])>cap:return False
        if rule=='FixedMerge':return z['setting']=='M_C256_P24x100'
        if rule in ('Merge','HigherScore'):return z['family']==rule
        return z['family'] in ('HNSW','PQ')
    subset=list(filter(allowed,cal))
    assert len(subset)==d['candidates']
    metric={'Recall5':'r5_pct','Recall1':'r1_pct','FirstInFive':'first_in_five_pct','I5':'i5'}.get(rule,'coverage_pct')
    if not subset:assert d['choice']=='NA';continue
    best=sorted(subset,key=lambda z:(-float(z[metric]),float(z['p95_ms']),z['setting']))[0]
    assert best['setting']==d['choice']
    v=np.array(lats[d['choice']])
    assert abs(np.mean(v>cap*1e6)*100-float(final['over_budget_pct']))<1e-6
    assert int(final['full'])==int(summary[(11,d['choice'],1,'serial'),'holdout']['full'])
lookup=read(r/'local_paths.json') if (r/'local_paths.json').exists() else {}
assert len(rows('table4'))==64 and len(rows('linux_builds'))==4
dual=0
for (s,n),ids in observed.items():
    if '_' not in n:continue
    op,h,p=n.split('_')
    for j,(a,b,x) in enumerate(zip(observed[s,h][:,:5],observed[s,p][:,:5],ids[:,:5])):
        v=q[j].astype('float64')
        if op=='S':
            assert np.array_equal(x,a) or np.array_equal(x,b)
            assert np.max(db[x]@v)>=max(np.max(db[a]@v),np.max(db[b]@v))-2e-6
        else:
            u=set(a)|set(b)
            assert set(x)<=u and len(set(x))==5
            rest=sorted(u-set(x))
            if rest:assert (db[x]@v).min()>=(db[rest]@v).max()-2e-6
        dual+=1
print('PASS independent verification',len(observed),'configurations',len(summary)//2,'worker settings',dual,'dual-query checks',len(raw['choices']),'policy decisions')
(t/'verified.json').write_text(json.dumps(dict(audit=digest(t/'audit.json'),dual_queries=dual,configuration_seeds=len(observed),decisions=len(raw['choices'])),indent=2))

