"""Check placement and dynamic governor telemetry independently of the frozen verifier."""
import sys,json,csv,hashlib,statistics as st
from pathlib import Path
p=Path(sys.argv[1]);q=p/'summary'
def get(f):return json.loads(f.read_text())
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def put(f,seq):
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(seq[0]));w.writeheader();w.writerows(seq)
assert __debug__
a=get(q/'audit.json')
assert a['profile']=='scnet8' and a['keys']==175 and a['rounds']==823 and a['queries']==1940634
assert get(q/'verified.json')['audit']==sha(q/'audit.json')
assert get(p/'stamp.json')['bundle']==sha(Path(__file__).resolve().with_name('SHA256SUMS'))
host=get(p/'host.json')['placement'];end=get(p/'placement_end.json')
assert host['job']==end['job'] and host['affinity']==end['affinity']==list(range(8))
def freq(v,cpus):
    assert v['cpus']==cpus and set(v['governors'])=={'conservative'}
    valid=[int(z) for z in v['kHz'] if z.isdigit()]
    return st.median(valid) if len(valid)==len(cpus) else 'NA'
samples=[]
for f in sorted(p.glob('*/done.json')):
    for x in get(f)['rows']:
        cpus=list(range(8))
        samples.append({**{k:x[k] for k in ('seed','setting','workers','rep','mode')},
                        'before_khz':freq(x['before'],cpus),'after_khz':freq(x['after'],cpus),
                        'major_faults':x['major']})
assert len(samples)==a['rounds']
for k in 'CDEP':
    x=get(p/('build_'+k+'.json'))
    n=6 if k=='P' else 8
    assert x['threads']==n and x['cpus']==list(range(n))
    for phase in ('before','after'):freq(x[phase],x['cpus'])
put(q/'policy_samples.csv',samples)
groups={}
for row in rows(q/'rounds.csv'):
    if row['pool']=='holdout':
        key=tuple(row[k] for k in ('seed','setting','workers','mode'))
        groups.setdefault(key,[]).append(row)
assert len(groups)==a['keys']
spread=[]
for key,g in sorted(groups.items()):
    d=dict(zip(('seed','setting','workers','mode'),key));d['n']=len(g)
    for col in ('qps','p95_ms'):
        vals=[float(x[col]) for x in g]
        d[col+'_median']=st.median(vals)
        d[col+'_min']=min(vals);d[col+'_max']=max(vals)
        d[col+'_relative_range']=(max(vals)-min(vals))/st.median(vals) if len(vals)>1 else 'NA'
    spread.append(d)
put(q/'stability.csv',spread)
diff=rows(q/'archive_comparison.csv')
assert len(diff)==37
totals={k:sum(int(row[k]) for row in diff) for k in ('ordered_diff','seed_set_diff','path_diff','full_disagreements')}
audit={'profile':'scnet8','recheck_generation':'separate from dedicated 16-core profile',
       'worker_grid':[1,2,4,8],'archive_changes':totals,'audit':sha(q/'audit.json'),
       'extra':{f:sha(q/f) for f in ['stability.csv','policy_samples.csv']},
       'major_fault_rounds':sum(int(x['major_faults'])>0 for x in samples),
       'status':'REVIEW' if any(totals.values()) else 'ID_MATCH'}
(q/'scnet8.json').write_text(json.dumps(audit,indent=2))
print(audit)
if any(totals.values()):raise SystemExit('Review all archived ID differences before interpretation')
