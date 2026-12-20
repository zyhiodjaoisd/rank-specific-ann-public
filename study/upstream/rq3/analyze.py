"""Recompute decisions from calibration alone, then read evaluation outcomes."""
from pathlib import Path
import hashlib,sys,csv,json,statistics,collections,os
import numpy as np
r=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def emit(f,x):
    t=f.with_suffix('.tmp')
    t.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False),encoding='utf8')
    t.replace(f)
def tab(name,rows):
    assert rows
    f=t/(name+'.csv')
    with f.open('w',encoding='utf8',newline='') as a:
        w=csv.DictWriter(a,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def hits(A,B):return (A[:,:,None]==B[:,None,:]).any(1)
def pct(x):return round(100*float(np.mean(x)),7)
def ms(x):return float(x)*1e-6
def q95(x):return ms(np.quantile(x,.95))
def med(x):return float(np.median(x))
t=out/'summary';t.mkdir(exist_ok=True)
stamp=read(out/'stamp.json')
assert read(out/'complete.json')==stamp and __debug__
profile=stamp['profile']
for name in ('bench.py','path_expand.py','protocol_rq3.md','menu.json','manifest.json'):assert sha(r/name)==stamp[name]
m=read(r/'menu.json')
config=m['profiles'][profile]
D=r/'data'
gold=np.load(D/'gold.npy')[np.r_[0:358,1558:3558]]
gt=np.load(D/'exact.npy')
assert len(gt)==len(gold)==2358
def family(k):
    if k=='Flat':return 'Flat'
    if k.startswith('M_'):return 'Merge'
    if k.startswith('S_'):return 'HigherScore'
    return 'PQ' if k.startswith('P') else 'HNSW'
singles=[a+str(h) for a in m['arms'] for h in m['ef']]+[f'P{n}x{k}' for n,k in m['pq']]
dual=[f'{method}_{a}_{b}' for method in 'MS' for a,b in m['pairs']]
expected={}
for s in m['seeds']:
    for name in singles+dual+['Flat'] if s==11 else m['repeat']:
        for w in [1] if s!=11 or name=='Flat' else m['workers']:
            for mode in (['serial','split'] if w>1 and name in dual else ['serial']):
                expected[s,name,w,mode]=1 if name=='Flat' else config['anchors'] if s!=11 else config['rounds'] if w==1 else config['throughput']
logs=collections.defaultdict(list);memory=[];build=read(D/'build.json')
build_runs={}
for arm in 'CDEP':
    b0=read(out/f'build_{arm}.json')
    assert b0['kernel']==stamp['kernel'] and b0['profile']==profile and b0['stamp']==sha(out/'stamp.json')
    assert b0['seed']==11 and b0['ntotal']==1000000 and b0['archive']==build['11_'+arm]['sha'] and not b0['used_for_retrieval']
    build_runs[arm]=b0
tab('linux_builds',[dict(arm=k,threads=v['threads'],seed=11,ntotal=v['ntotal'],host=v['kernel'],profile=profile,build_s=v['build_s'],train_s=v['train_s'],add_s=v['add_s'],peak_MiB=v['peak_kib']/1024) for k,v in build_runs.items()])
snap_rows=[]
for f in sorted(out.glob('*/done.json'),key=lambda f:f.parent.name):
    meta=read(f);G=meta['rows'][0];g=G['group'];s=G['seed']
    b=meta['footprint']
    assert b['embedded']+b['vector']==1536000000
    if g!='P':
        assert meta['proof']['zero_copy'] and meta['proof']['original_sha256']==read(r/'manifest.json')['docs.npy']
    size=b['vector']+b['order']+b['csr']+b['index']
    old=size+1536000000-b['order']//2 if g[0] in 'CDE' else size+(1536000000 if g=='flat' else 0)
    members=[build[f'{s}_{k}'] for k in g] if g!='flat' else []
    memory.append(dict(seed=s,resident_group=g,**b,shared_component_bytes=size,
                       independent_component_bytes=size+(1536000000+b['csr'] if len(g)==2 else 0),
                       legacy_component_bytes=old,host_build_s=sum(build_runs[k]['build_s'] for k in g) if g!='flat' and s==11 else 'NA',
                       parent_peak_RSS_MiB=meta['peak_kib']/1024,child_max_RSS_MiB=max(a['peak_kib'] for a in meta['rows'])/1024,
                       sampled_group_PSS_MiB=max(a['pss_kib'] for a in meta['rows'])/1024,
                       largest_private_growth_MiB=max(a['private_growth_kib'] for a in meta['rows'])/1024,load_s=meta['loading_s'],
                       archived_windows_build_s=sum(k['build_s'] for k in members) if members else 'NA',
                       archive_index_file_bytes=sum(k['bytes'] for k in members) if members else 'NA'))
    for row in meta['rows']:
        key=(row['seed'],row['setting'],row['workers'],row['mode'])
        assert row['processes']==key[2] and len(row['snapshots'])==3
        assert row['pss_kib']==max(m0['Pss'] for m0 in row['snapshots'])
        assert row['private_growth_kib']==row['snapshots'][2]['Private_Dirty']-row['snapshots'][1]['Private_Dirty']
        for tag,snap in zip(('spawn','warm','end'),row['snapshots']):
            snap_rows.append(dict(seed=s,group=g,setting=key[1],workers=key[2],mode=key[3],rep=row['rep'],phase=tag,
                                  group_PSS_MiB=snap['Pss']/1024,private_dirty_MiB=snap['Private_Dirty']/1024,
                                  summed_RSS_including_duplicate_pages_MiB=snap['Rss']/1024))
        assert key in expected and row['lanes']==row['workers']//(2 if row['mode']=='split' else 1)
        path=f.parent/row['trace']
        assert sha(path)==row['sha']
        logs[key].append((path,row))
assert set(logs)==set(expected),(set(expected)-set(logs))
for k,series in logs.items():
    assert sorted(x[1]['rep'] for x in series)==list(range(expected[k]))
tab('memory',memory)
tab('pss_samples',snap_rows)
locations=read(r/'local_paths.json') if (r/'local_paths.json').exists() else {}
db=np.load(r/locations.get('docs.npy','data/docs.npy'))
queries=np.load(D/'fp32_q.npy')[np.r_[0:358,1558:3558]]
def distances(ids,q):
    dist=1.-np.einsum('ijd,id->ij',db[ids],q,dtype=np.float64,optimize=False)
    assert np.isfinite(dist).all() and dist.min()>0
    return np.sort(dist,axis=1)
def i5(ids,exact,q):
    ratio=distances(ids,q)/distances(exact,q)
    assert ratio.min()>=1-1e-8
    return float(np.mean(1./np.mean(ratio,axis=1)))
icache={}

def fields(k):
    s,name,w,mode=k
    return dict(seed=s,setting=name,family=family(name),workers=w,mode=mode)
def score(k,split):
    cal=split=='cal'
    target=slice(0,358) if cal else slice(358,2358)
    exact=gt[target];supports=gold[target]
    trace=[];last=None;times=[]
    for path,meta in logs[k]:
        raw=np.load(path,mmap_mode='r')
        assert raw.shape==(2358,25)
        # Slice before sorting. Keep only the requested pool.
        a=raw[target]
        rng=np.random.default_rng(m['schedule']+meta['rep'])
        order=rng.permutation(358)
        if not cal:order=rng.permutation(2000)+358
        assert np.array_equal(a[:,0],order)
        a=a[np.argsort(a[:,0])]
        assert np.array_equal(a[:,0],np.arange(2358)[target])
        assert (a[:,1]<a[:,2]).all() and (a[:,2]<a[:,3]).all()
        assert a[:,4].min()==0 and a[:,4].max()==meta['lanes']-1
        for lane in range(meta['lanes']):
            part=a[a[:,4]==lane];part=part[np.argsort(part[:,1])]
            assert np.all(part[1:,1]>=part[:-1,3])
        ids=a[:,5:10];paths=a[:,10:]
        assert ids.min()>=0 and (np.diff(np.sort(ids),axis=1)>0).all()
        assert paths.min()>=-1 and a[:,5:].max()<1000000
        if last is not None:assert np.array_equal(last,a[:,5:])
        last=a[:,5:].copy()
        ann=a[:,2]-a[:,1];end=a[:,3]-a[:,1];times.append(end)
        trace.append(dict(**fields(k),pool=split,rep=meta['rep'],queries=len(a),ann_p50_ms=ms(med(ann)),ann_p95_ms=q95(ann),
                          p50_ms=ms(med(end)),p95_ms=q95(end),expand_p95_ms=q95(end-ann),qps=len(a)*1e9/(int(a[:,3].max())-int(a[:,1].min())),
                          joint_major_faults=meta['major'],joint_minor_faults=meta['minor'],child_max_RSS_MiB=meta['peak_kib']/1024,group_pss_MiB=meta['pss_kib']/1024,private_growth_MiB=meta['private_growth_kib']/1024))
    full=(hits(paths,supports)|(supports<0)).all(1)
    overlap=hits(ids,exact)
    p95=[x['p95_ms'] for x in trace]
    if (k[:2],split) not in icache:icache[k[:2],split]=i5(ids,exact,queries[target])
    record=dict(**fields(k),i5=icache[k[:2],split],sampled_pss_MiB=max(x['group_pss_MiB'] for x in trace),pool=split,queries=len(a),repeats=len(trace),r1_pct=pct(ids[:,0]==exact[:,0]),first_in_five_pct=pct(overlap[:,0]),
                r5_pct=pct(overlap),full=int(full.sum()),coverage_pct=pct(full),
                **{key:med([x[key] for x in trace]) for key in ('ann_p50_ms','ann_p95_ms','p50_ms','p95_ms','expand_p95_ms','qps')},
                p95_min_ms=min(p95),p95_max_ms=max(p95),p95_max_min_ratio=max(p95)/min(p95))
    return record,trace,last,np.concatenate(times),full
cal={};rows=[];arch={};baseline={}
for k in sorted(logs):
    a,b,ids,_,_=score(k,'cal');cal[k]=a;rows+=b
    assert np.array_equal(baseline.setdefault(k[:2],ids),ids)
tab('calibration',list(cal.values()))
hist='M_C256_P24x100'
budgets=[(str(x)+'ms',x) for x in m['budgets_ms']]+[('MergeP95',cal[11,hist,1,'serial']['p95_ms'])]
decisions=[]
for budget,cap in budgets:
    feasible=[v for (s,n,w,mode),v in cal.items() if s==11 and w==1 and mode=='serial' and v['p95_ms']<=cap and n!='Flat']
    for rule,metric,types in [('Recall5','r5_pct',['HNSW','PQ']),('Recall1','r1_pct',['HNSW','PQ']),('FirstInFive','first_in_five_pct',['HNSW','PQ']),('I5','i5',['HNSW','PQ']),('Coverage','coverage_pct',['HNSW','PQ']),('Merge','coverage_pct',['Merge']),('HigherScore','coverage_pct',['HigherScore']),('FixedMerge','coverage_pct',['Merge'])]:
        options=[v for v in feasible if v['family'] in types and (rule!='FixedMerge' or v['setting']==hist)]
        champ=min(options,key=lambda v:(-v[metric],v['p95_ms'],v['setting'])) if options else None
        decisions.append(dict(budget=budget,limit_ms=cap,rule=rule,candidates=len(options),choice=champ['setting'] if champ else 'NA',
                            selected_cal_p95_ms=champ['p95_ms'] if champ else 'NA',metric=metric,cal_value=champ[metric] if champ else 'NA'))
lock=t/'selection.lock.json'
sealed=dict(calibration_sha=sha(t/'calibration.csv'),choices=decisions)
if lock.exists():assert read(lock)==sealed
else:emit(lock,sealed)
print('SEALED',sha(lock),flush=True)
hold={};baseline={};latency={};complete={};changed=[]
for s in m['seeds']:arch[s]=dict(np.load(D/f'{s}_reference.npz'))
for k in sorted(logs):
    z,b,ids,c,y=score(k,'holdout');rows+=b;hold[k]=z
    s,n,w,mode=k
    assert np.array_equal(baseline.setdefault((s,n),ids),ids),(k,'concurrency changes outputs')
    if w==1:
        latency[s,n]=c;complete[s,n]=y
        if n+'_ids' in arch[s]:
            ref=arch[s][n+'_ids'][358:];p0=arch[s][n+'_paths'][358:]
            gold0=gold[358:]
            ref_y=(hits(p0,gold0)|(gold0<0)).all(1)
            changed.append(dict(seed=s,setting=n,ordered_diff=int((ref!=ids[:,:5]).any(1).sum()),
                                seed_set_diff=int((np.sort(ref)!=np.sort(ids[:,:5])).any(1).sum()),
                                path_diff=int((p0!=ids[:,5:]).any(1).sum()),full_disagreements=int((ref_y!=y).sum()),net_count=int(y.sum()-ref_y.sum())))
tab('rounds',rows);tab('operating_points',list(hold.values()));tab('archive_comparison',changed)
for dec in decisions:
    name=dec['choice']
    same=next(i['choice'] for i in decisions if i['budget']==dec['budget'] and i['rule']=='Recall5')
    h=hold.get((11,name,1,'serial'))
    ok=h is not None
    dec.update(coverage_pct=h['coverage_pct'] if ok else 'NA',full=h['full'] if ok else 'NA',
               p95_ms=h['p95_ms'] if ok else 'NA',qps=h['qps'] if ok else 'NA',
               p95_violates=int(h['p95_ms']>dec['limit_ms']) if ok else 'NA',
               over_budget_pct=pct(latency[11,name]>dec['limit_ms']*1e6) if ok else 'NA',
               diff_vs_R5=int(complete[11,name].sum()-complete[11,same].sum()) if ok and same!='NA' else 'NA')
tab('budget_decisions',decisions)
tab('table4',[dict(**z,ann_p95_ms=hold[11,z['choice'],1,'serial']['ann_p95_ms'] if z['choice']!='NA' else 'NA',
                    sampled_pss_MiB=hold[11,z['choice'],1,'serial']['sampled_pss_MiB'] if z['choice']!='NA' else 'NA',
                    linux_build_s=next(u['host_build_s'] for u in memory if u['seed']==11 and u['resident_group']==logs[11,z['choice'],1,'serial'][0][1]['group']) if z['choice']!='NA' else 'NA') for z in decisions])
memory_lut={(u['seed'],u['resident_group']):u for u in memory}
points=[]
for key,x in hold.items():
    s,n,w,mode=key
    if s!=11 or n=='Flat':continue
    mem=memory_lut[s,logs[key][0][1]['group']]
    points.append({**x,'components_MiB':mem['shared_component_bytes']/2**20})
front=[]
for v in points:
    for axis,sign in [('p95_ms',-1),('qps',1),('r5_pct',1),('sampled_pss_MiB',-1),('components_MiB',-1)]:
        peers=[x for x in points if x['workers']==v['workers']]
        dominated=any(sign*(x[axis]-v[axis])>=0 and x['full']>=v['full'] and (x[axis]!=v[axis] or x['full']>v['full']) for x in peers)
        front.append(dict(**v,axis=axis,frontier=int(not dominated)))
tab('frontier',front)
emit(t/'audit.json',dict(profile=profile,keys=len(logs),rounds=sum(expected.values()),queries=sum(expected.values())*2358,
     calibration_sha=sha(t/'calibration.csv'),choice_sha=sha(lock),archive_rows=len(changed),summary_sha={x.name:sha(x) for x in t.glob('*.csv')}))
print('PASS',len(logs),sum(expected.values()),'points / rounds',sum(u['full_disagreements'] for u in changed),'archived coverage changes')

