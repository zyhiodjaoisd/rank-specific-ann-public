"""Independent checks of per-query sets, paired contrasts and calibration. NumPy only."""
from pathlib import Path
import sys, csv, json, hashlib
import numpy as np
d=Path(__file__).resolve().parent;p=d.parent
seed=int(sys.argv[1]);sub=d/f's{seed}';t=d/'tables'
assert seed in (11,23,37) and __debug__
cfg=json.loads((p/'config.json').read_text())
out=p/'seed11' if seed==11 else sub
def read(name):
    with (t/(name+'.csv')).open() as f:return [r for r in csv.DictReader(f) if int(r['seed'])==seed]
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
arms='ABCDE'
pair={(r['arm'],r['basis'],r['pool']):r for r in read('pairs')}
tests={(r['arm'],r['setting'],r['pool']):r for r in read('operating_points')}
matches={(r['arm'],r['basis']):r for r in read('matches')}
checks=nr=0
pqcache={}
for arm in arms:
    kind,shuf,m,efc=cfg['conditions'][arm]
    ref=arr(kind+'_exact');gt=ref['ids'];scores=ref['scores']
    assert np.all(np.diff(scores,axis=1)<=0)
    strict=np.all(scores[:,:5]-scores[:,1:6]>1e-12,axis=1)
    pools={**sets,**{k+'_strict':[i for i in s if strict[i]] for k,s in sets.items()}}
    graph=arr(arm+'_graph');hraw=arr(arm+'_raw');perm=hraw['order']
    expected=np.random.default_rng(17120000+seed).permutation(1000000) if shuf else np.arange(1000000)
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
    assert np.array_equal(np.sort(np.random.default_rng(13122026 if seed==11 else seed).choice(1000000,65536,replace=False)),raw['training'])
    lookup=arr(arm+'_eval');lookup.update(arr(kind+'_pq_eval'))
    menu=cfg['h_ef'].copy()
    if arm=='E':
        menu+=[16,24,32,48,64,96]
        lookup.update(np.load(sub/'E_low_eval.npz'))
        hraw.update(np.load(sub/'E_low_raw.npz'))
    counters={}
    for tag in [f'H{k}' for k in menu]+[f'P{x}x{y}' for x,y in cfg['pq_menu']]:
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
    choices={'fixed':('H256','P24x100')}
    for basis,l,u in [('original90',90,93),('low',90,93),('mid',94,96),('high',96.5,98.5)]:
        options=[]
        for h in cfg['h_ef'] if basis=='original90' else menu:
            for a,b in cfg['pq_menu']:
                one,two=[counters[k][:358,0].sum()/17.9 for k in [f'H{h}',f'P{a}x{b}']]
                if min(one,two)>=l and max(one,two)<=u and abs(one-two)<=1:
                    options.append((round(abs(one-two),8),round(abs(one+two-l-u),8),h,a,b))
        z=matches[arm,basis]
        assert int(z['candidates'])==len(options)
        if options:
            _,_,h,a,b=min(options)
            choices[basis]=(f'H{h}',f'P{a}x{b}')
            assert choices[basis]==(z['H'],z['P'])
        else:assert z['H']==z['P']=='NA'
    if arm=='D':choices['anchor93']=('H128','P48x100')
    if arm=='E':choices.update(anchor96=('H128','P64x200'),anchor98=('H256','P128x400'))
    for basis,(ha,pa) in choices.items():
        for pool,s in pools.items():
            r=pair[arm,basis,pool]
            assert r['H']==ha and r['P']==pa
            delta=counters[ha][list(s)]-counters[pa][list(s)]
            assert list(delta.sum(0)[1:4])==[int(r[x]) for x in ['first_gap','full_gap','fix_gap']]
            assert int(r['H_only'])==(delta[:,2]==1).sum() and int(r['P_only'])==(delta[:,2]==-1).sum()
            if pool=='holdout':
                v=np.load(t/'holdout.npz')[f'{seed}_{arm}_{basis}']
                assert np.array_equal(v[0]-v[1],delta[:,:4])
            nr+=1
assert checks==len(tests)==468 and nr==len(pair)
print('PASS',seed,checks,'operating point rows,',nr,'paired rows')
# Count IVF stages separately via query-level list IDs and native pre-refinement rows.
a=dict(np.load(sub/'posting.npz'))
assert np.array_equal(a['gt'],gt[:,:5])
assert np.array_equal(a['owner'][a['gt']],a['list_id'])
assert np.array_equal(np.take_along_axis(a['centroids'],a['centroid_rank'].astype(int)-1,axis=1),a['list_id'])
for n,k in cfg['pq_menu']:
    r=f'P{n}x{k}'
    sublist=a[r+'_probes'];short=a[r+'_rows']
    assert np.array_equal((a['list_id'][:,:,None]==sublist[:,None,:]).any(2),a[r+'_scanned'])
    assert np.array_equal((a['gt'][:,:,None]==short[:,None,:]).any(2),a[r+'_short'])
    assert np.array_equal((a['gt'][:,:,None]==lookup[r+'_ids'][:,None,:]).any(2),a[r+'_kept'])
    assert not np.any(a[r+'_short']&~a[r+'_scanned']) and not np.any(a[r+'_kept']&~a[r+'_short'])
    print(seed,r,'centroid rank vs scanned mismatches',int(((a['centroid_rank']<=n)!=a[r+'_scanned']).sum()))
for r in read('mechanism'):
    assert int(r['n'])==sum(int(r[j]) for j in ['outside','shortlist_loss','rerank_loss','kept'])
print('PASS',seed,'IVF diagnostics')

