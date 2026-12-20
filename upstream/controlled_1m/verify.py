"""Independent checks of per-query sets, paired contrasts and calibration. NumPy only."""
from pathlib import Path
import sys, csv, json, hashlib
import numpy as np
p=Path(__file__).resolve().parent
cfg=json.loads((p/'config.json').read_text())
out=p/'seed11'
def read(name):
    with (p/'results'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def arr(name):return dict(np.load(out/(name+'.npz')))
def digest(a):return hashlib.sha256(a).hexdigest()
def obj(f):return json.loads(f.read_text())
qids=obj(p/'rows.json');g=np.load(p/'gold.npy')
assert g.shape==(3558,15) and len(set(i[2] for i in qids))==3558
gold=[set(r[r>=0]) for r in g]
assert all(len(r)>=2 for r in gold)
assert sum(map(len,gold[1558:]))==len(set().union(*gold[1558:]))
assert not set().union(*gold[:1558])&set().union(*gold[1558:])
sets={'cal':range(358),'original':range(358,1158),'additional':range(1158,1558),'holdout':range(1558,3558)}
for d in ['hotpot','musique']:sets['original_'+d]=[i for i in sets['original'] if qids[i][0]==d]
arms='ABCDE' if '--partial' not in sys.argv else ''.join(r['arm'] for r in read('holdout'))
pair={(r['arm'],r['basis'],r['pool']):r for r in read('pairs')}
tests={(r['arm'],r['setting'],r['pool']):r for r in read('operating_points')}
matches={r['arm']:r for r in read('matches')}
checks=nr=0
pqcache={}
for arm in arms:
    kind,shuf,m,efc=cfg['conditions'][arm]
    ref=arr(kind+'_exact');gt=ref['ids'];scores=ref['scores']
    assert np.all(np.diff(scores,axis=1)<=0)
    strict=np.all(scores[:,:5]-scores[:,1:6]>1e-12,axis=1)
    pools={**sets,**{k+'_strict':[i for i in s if strict[i]] for k,s in sets.items()}}
    graph=arr(arm+'_graph');hraw=arr(arm+'_raw');perm=hraw['order']
    expected=np.random.default_rng(17120011).permutation(1000000) if shuf else np.arange(1000000)
    assert np.array_equal(perm,expected)
    assert np.array_equal(perm[graph['position']],gt[:,0])
    assert np.allclose(graph['margin15'],scores[:,0]-scores[:,4])
    assert np.allclose(graph['margin12'],scores[:,0]-scores[:,1])
    assert np.array_equal(graph['all_in'][graph['position']],graph['indegree'])
    assert np.array_equal(graph['all_out'][graph['position']],graph['outdegree'])
    assert graph['all_in'].sum()==graph['all_out'].sum() and graph['all_out'].max()<=2*m
    for key in ['all_from','all_to']:
        assert np.array_equal(perm[graph[key]==0],[graph['entry_id']])
    meta=obj(out/(arm+'.json'))
    if arm!='E':assert meta['level_sha']==obj(out/'A.json')['level_sha']
    assert meta['order_sha']==digest(expected) and meta['settings']==cfg['conditions'][arm]
    raw=arr(kind+'_pq')
    assert np.array_equal(np.sort(np.random.default_rng(13122026).choice(1000000,65536,replace=False)),raw['training'])
    lookup=arr(arm+'_eval');lookup.update(arr(kind+'_pq_eval'))
    counters={}
    for tag in [f'H{k}' for k in cfg['h_ef']]+[f'P{x}x{y}' for x,y in cfg['pq_menu']]:
        letter=arm if tag.startswith('H') else kind
        if (letter,tag) in pqcache:
            counters[tag]=pqcache[letter,tag];continue
        ori,fix,paths=[lookup[tag+'_'+name] for name in ('ids','fix','paths')]
        assert np.array_equal(ori,hraw['seeds'+tag[1:]] if letter==arm else raw[tag][:,:5])
        direct=lookup[tag+'_direct']
        assert np.array_equal(direct,hraw[tag] if letter==arm else raw[tag])
        counts=[]
        for i,answer in enumerate(gold):
            native=set(ori[i]);rest=set(fix[i]);top=set(gt[i,:5]);first=gt[i,0]
            assert len(native)==len(rest)==len(top)==5 and first in rest and rest<=native|{first}
            if first in native:assert np.array_equal(paths[0,i],paths[1,i]) and rest==native
            else:assert len(native-rest)==1
            counts.append([len(native&top),int(first in native and first in answer),int(answer<=set(paths[0,i])),int(answer<=set(paths[1,i])),int(answer<=set(direct[i]))])
        v=np.asarray(counts)
        counters[tag]=v
        if letter==kind:pqcache[letter,tag]=v
        for pool,s in pools.items():
            row=tests[letter,tag,pool]
            assert list(v[list(s)].sum(0))==[int(row[k]) for k in ['correct5','gold1','complete','restored','direct15']]
            checks+=1
    options=[]
    for h in cfg['h_ef']:
        for a,b in cfg['pq_menu']:
            one,two=[counters[k][:358,0].sum()/17.9 for k in [f'H{h}',f'P{a}x{b}']]
            if min(one,two)>=90 and max(one,two)<=93 and abs(one-two)<=1:
                options.append((round(abs(one-two),8),round(abs((one+two)*.5-91.5),8),h,a,b))
    chosen=' '.join(map(str,min(options)[2:])) if options else 'NA'
    assert matches[arm]['chosen']==chosen
    for basis in ['fixed','matched']:
        for pool,s in pools.items():
            if basis=='matched' and not options:
                assert (arm,basis,pool) not in pair;continue
            r=pair[arm,basis,pool];h,a,b=[256,24,100] if basis=='fixed' else min(options)[2:]
            assert r['H']==f'H{h}' and r['P']==f'P{a}x{b}'
            delta=counters[r['H']][list(s)]-counters[r['P']][list(s)]
            assert list(delta.sum(0)[1:4])==[int(r[x]) for x in ['first_gap','full_gap','fix_gap']]
            assert int(r['Honly'])==(delta[:,2]==1).sum() and int(r['Ponly'])==(delta[:,2]==-1).sum()
            nr+=1
    print('verified',arm,len(options),'eligible matches',flush=True)
assert checks==len(tests) and nr==len(pair)
print('PASS',checks,'operating point rows,',nr,'paired rows')

