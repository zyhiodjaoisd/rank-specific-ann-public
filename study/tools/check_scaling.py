"""Exploratory within-query and all-setting checks of the SCNet timing crossover."""
import csv, hashlib, io, json, sys
from pathlib import Path
from statistics import median

R = Path(__file__).resolve().parents[1]
S = R/'checks/scnet8/summary'
D = R/'checks/scaling'
B = R/'checks/boundaries'
if not __debug__:
    raise RuntimeError('Run with assertions on.')

def encoded(rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode('ascii')

def grid():
    raw = S/'rounds.csv'
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == json.loads((S/'audit.json').read_bytes())['summary_sha']['rounds.csv']
    points = {}
    families = {}
    with raw.open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            if (r['seed'],r['pool'],r['mode']) != ('11','holdout','serial') or r['family'] not in ('HNSW','PQ'):
                continue
            name, w, i = r['setting'], int(r['workers']), int(r['rep'])
            assert families.setdefault(name, r['family']) == r['family']
            assert r['queries'] == '2000' and r['joint_major_faults'] == '0'
            assert (name,w,i) not in points
            points[name,w,i] = float(r['ann_p50_ms'])
    assert len(points)==27*4*5
    assert sum(f=='HNSW' for f in families.values())==21 and sum(f=='PQ' for f in families.values())==6
    result = []
    by_family = {'PQ':[], 'HNSW':[]}
    for name in sorted(families):
        m = {w:median(points[name,w,i] for i in range(5)) for w in (1,2,4,8)}
        ratio = m[8]/m[1]
        by_family[families[name]].append(ratio)
        result.append(dict(setting=name, family=families[name], **{'search_p50_ms_w'+str(w):format(v,'.7f') for w,v in m.items()},
                           ratio_8_over_1=format(ratio,'.6f')))
    for family, v in by_family.items():
        print(family, len(v), 'search p50 ratio span', min(v), max(v))
    assert [round(f(by_family[g]),3) for g in ('HNSW','PQ') for f in (min,max)]==[1.825,2.725,1.002,1.039]
    return encoded(result), points

def questions(points):
    import numpy as np
    inp = B/'scnet_times.npz'
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == json.loads((B/'manifest.json').read_bytes())['checks/boundaries/scnet_times.npz']
    targets = ('E256','P48x200')
    width = (1,8)
    with np.load(inp, allow_pickle=False) as f:
        data = {(k,w):np.stack([f[f'{k}_{w}_{i}'] for i in range(5)]) for k in targets for w in width}
    for (k,w), x in data.items():
        assert x.shape==(5,2000,2) and np.all(x>0)
        for i, row in enumerate(x):
            assert abs(np.median(row[:,0])/1e6-points[k,w,i]) < 1e-8
    rows = []
    for stage in ('search','full'):
        raw = {k:(x[:,:,0] if stage=='search' else x.sum(axis=2)) for k,x in data.items()}
        m = {k:np.median(v,axis=0) for k,v in raw.items()}
        a,b = targets
        sooner = m[a,1] < m[b,1]
        later = m[a,8] > m[b,8]
        assert not any(np.any(m[a,w]==m[b,w]) for w in width)
        ratios = {k:m[k,8]/m[k,1] for k in targets}
        row = dict(stage=stage, n=len(sooner), H_faster_1=sooner.sum(), H_slower_8=later.sum(),
                   H_faster_1_slower_8=(sooner & later).sum(), H_slower_1_faster_8=((~sooner) & (~later)).sum())
        # Require a reversal for *every* choice of one repetition per arm and worker count.
        win_1 = raw[a,1].max(0)<raw[b,1].min(0)
        lose_8 = raw[a,8].min(0)>raw[b,8].max(0)
        row['reverses_for_all_round_choices'] = (win_1 & lose_8).sum()
        for k,x in ratios.items():
            for p in (5,50,95):
                row[k+'_slowdown_p'+str(p)]=format(np.percentile(x,p),'.6f')
        rows.append(row)
        print(stage, row)
    assert [int(r['H_faster_1_slower_8']) for r in rows]==[1919,1981]
    return encoded(rows)

if __name__=='__main__':
    g, points = grid()
    publish = '--write-scratch' in sys.argv
    outputs = {'settings.csv':g}
    if publish or '--replayed' in sys.argv:
        outputs['questions.csv']=questions(points)
    if publish:
        target = R/'work/scaling'
        target.mkdir(parents=True, exist_ok=True)
        for name,x in outputs.items():
            (target/name).write_bytes(x)
    else:
        for name,x in outputs.items():
            assert (D/name).read_bytes()==x,name
        q=list(csv.DictReader((D/'questions.csv').read_text('ascii').splitlines()))
        assert [int(r['H_faster_1_slower_8']) for r in q]==[1919,1981]
        print('PASS scaling and query crossovers')
