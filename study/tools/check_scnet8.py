"""Replay the published eight-core summary from its pinned tables, offline."""
import csv, hashlib, json, math, sys
from collections import defaultdict
from pathlib import Path
from statistics import median

R = Path(__file__).resolve().parents[1]
D = R/'checks/scnet8'
S = D/'summary'
B = R/'upstream/scnet8'
M = 'M_C256_P24x100'
H = 'E256'
rules = ['Recall5','Recall1','FirstInFive','I5','Coverage','Merge','HigherScore','FixedMerge']
if not __debug__:
    raise RuntimeError('Run without -O')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def js(p):
    return json.loads(p.read_bytes())

def rows(name, root=S):
    with (root/(name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def key(r):
    return (r['seed'], r['setting'], int(r['workers']), r['mode'], r['pool'])

def check():
    # Separate profile. No fallback to a pilot or to the 16-worker design.
    assert sha(D/'receipt.json')=='e2502efdb96bab1b7e25f65144a7d6f5e06e7c471ddbd06be9744ab3488cc59c'
    assert sha(S/'audit.json')=='3a53319aeb3cf3dda5cffc65485f94181f7bab73bcdc3abc25e604daef267ab5'
    assert sha(S/'scnet8.json')=='c88fecffcaf7bce579813d9b8dc11ac2c63981e2fa6b6e7de7533f481d3eecdd'
    assert sha(S/'fig5.pdf')=='f6b72f1686dafbaa85b6dbcdbf8ac6c8faaccb744e21d1fecac92a7414ee6613'
    # The manuscript renders the same measured frontier with an additional numeric key.
    assert sha(R/'paper/fig/fig5.pdf')=='44d3b96d25827f9f0c3d581aa8bb0fa3f7afd92d52ba6c4ee575abd018180327'
    assert sha(S/'throughput.pdf')=='659dcb51acbe4a1fa00721108367c673035ae58b3735064af4450df2966482ee'
    a, c, v = (js(S/(n+'.json')) for n in ('audit','scnet8','verified'))
    receipt=js(D/'receipt.json')
    assert receipt['stamp']['profile']==a['profile']==c['profile']=='scnet8'
    assert sha(B/'SHA256SUMS')==receipt['stamp']['bundle']
    pins={n:h for h,n in (line.split('  ',1) for line in (B/'SHA256SUMS').read_text().splitlines())}
    for p in B.iterdir():
        if p.is_file() and p.name!='SHA256SUMS':
            assert sha(p)==pins[p.name], p
    assert all((B/n).is_file() for n in ['grid.sh','figures.py','analyze.py','verify.py','bench.py','protocol_rq3.md','menu.json'])
    assert c['worker_grid']==[1,2,4,8] and c['major_fault_rounds']==0 and c['status']=='ID_MATCH'
    assert v['audit']==c['audit']==sha(S/'audit.json')
    assert (v['configuration_seeds'],v['dual_queries'],v['decisions'])==(58,33012,64)
    for n,h in {**a['summary_sha'],**c['extra']}.items():
        assert sha(S/n)==h,n
    assert len(rows('archive_comparison'))==37
    for row in rows('archive_comparison'):
        assert all(int(row[k])==0 for k in ['ordered_diff','seed_set_diff','path_diff','full_disagreements','net_count'])
    points={key(r):r for f in ['calibration','operating_points'] for r in rows(f)}
    times=defaultdict(list)
    for r in rows('rounds'):
        times[key(r)].append(r)
    assert len(points)==len(times)==350 and set(points)==set(times)
    assert sum(len(group) for group in times.values())==2*823
    assert sum(int(row['queries']) for group in times.values() for row in group)==1940634
    for k, group in times.items():
        n=1 if k[1]=='Flat' else 5 if k[0]=='11' else 3
        assert len(group)==n and {int(r['rep']) for r in group}==set(range(n))
        for stat in ['p95_ms','qps']:
            assert math.isclose(median(float(r[stat]) for r in group),float(points[k][stat]),rel_tol=1e-10)
    lock=js(S/'selection.lock.json')
    assert sha(S/'selection.lock.json')==a['choice_sha']
    assert sha(S/'calibration.csv')==a['calibration_sha']==lock['calibration_sha']
    table={}
    def point(n,s='11',w=1,p='holdout'):
        return points[s,n,w,'serial',p]
    caps={str(x)+'ms':x for x in js(B/'menu.json')['budgets_ms']}
    caps['MergeP95']=float(point(M,p='cal')['p95_ms'])
    for r,locked in zip(rows('table4'),lock['choices'],strict=True):
        b,rule=r['budget'],r['rule']
        assert float(r['limit_ms'])==caps[b]
        assert (b,rule,r['choice'])==(locked['budget'],locked['rule'],locked['choice'])
        fam={'Merge':['Merge'],'FixedMerge':['Merge'],'HigherScore':['HigherScore']}.get(rule,['HNSW','PQ'])
        pool=[z for (s,n,w,m,p),z in points.items() if (s,w,m,p)==('11',1,'serial','cal')
              and z['family'] in fam and float(z['p95_ms'])<=caps[b] and (rule!='FixedMerge' or n==M)]
        assert len(pool)==int(r['candidates'])
        metric=dict(Recall5='r5_pct',Recall1='r1_pct',FirstInFive='first_in_five_pct',I5='i5').get(rule,'coverage_pct')
        assert r['metric']==metric
        choice=min(pool,key=lambda z:(-float(z[metric]),float(z['p95_ms']),z['setting']))['setting'] if pool else 'NA'
        assert choice==r['choice']
        if pool:
            assert r['selected_cal_p95_ms']==point(choice,p='cal')['p95_ms']
            assert all(r[k]==point(choice)[k] for k in ['p95_ms','full','qps','sampled_pss_MiB','coverage_pct'])
            assert float(r['p95_ms'])<=caps[b] and r['p95_violates']=='0'
        table[b,rule]=r
    assert set(table)=={(b,j) for b in caps for j in rules}
    for b,n,count in zip(caps,['NA']*5+['E128','E256','E256'],[0]*5+[9,13,15],strict=True):
        assert all((r['choice'],int(r['candidates']))==(n,count) for r in [table[b,j] for j in rules[:5]])
        if b!='MergeP95':
            assert all(table[b,j]['choice']=='NA' for j in rules[5:])
    assert [table['MergeP95',j]['choice'] for j in rules[5:]]==[M,'S_C256_P24x100',M]
    assert sha(D/'paired_coverage.csv')==receipt['paired_sha256']
    pairs=rows('paired_coverage',D)
    assert len(pairs)==2000
    for s,counts in zip(['11','23','37'],[(52,23),(61,29),(56,38)],strict=True):
        x=[int(r['H'+s]) for r in pairs]
        y=[int(r['M'+s]) for r in pairs]
        assert set(x)==set(y)=={0,1}
        assert (sum(x),sum(y))==(int(point(H,s)['full']),int(point(M,s)['full']))
        assert (sum(a>b for a,b in zip(x,y)),sum(a<b for a,b in zip(x,y)))==counts
        assert float(point(H,s)['p95_ms'])<float(point(M,s)['p95_ms'])
    assert sha(D/'pilot_table4.csv')=='929bf5390d2cec9bfbf5ee5fb85f67897eb7f8487f9c6ee9788c22990f833474'
    assert sha(D/'pilot_calibration.csv')=='ff3c81b9b5d5a69e89c9fa4279a3a521d785bb19d5a852e630acfde06a5b60e1'
    pilot={z['rule']:z for z in rows('pilot_table4',D) if z['budget']=='MergeP95'}
    assert [pilot[r]['choice'] for r in rules[:2]]==['E128','P64x200']
    assert int(pilot['Recall1']['full'])-int(pilot['Recall5']['full'])==50
    def feasible(rr,cap):
        return {z['setting'] for z in rr if z['seed']=='11' and z['workers']=='1' and z['family'] in ['PQ','HNSW'] and float(z['p95_ms'])<=cap}
    old=feasible(rows('pilot_calibration',D),float(pilot['Recall5']['limit_ms']))
    new=feasible(rows('calibration'),caps['MergeP95'])
    assert len(old)==len(new)==15 and old-new=={'P48x100','P48x200','P64x200'} and new-old=={'C512','D512','E256'}
    assert [round(float(point(n,w=8)['qps'])) for n in [H,M,'P48x200']]==[1191,1479,1738]
    assert point('P48x200')['full']==point(M)['full']=='1442'
    return table

def render(t):
    lines=[]
    for b,rule,group,name in [
        ('3ms','Recall5','Single','E128'),('4ms','Recall5','Single','E256'),
        ('MergeP95','Recall5','Single','E256'),('MergeP95','Merge','Merge','C256 + P$24{\\times}100$'),
        ('MergeP95','HigherScore','HigherScore','C256 + P$24{\\times}100$')]:
        z=t[b,rule]
        def f(field, digits=3):
            return format(float(z[field]),f'.{digits}f')
        cells=[f('limit_ms'),group,z['candidates'],name,f('selected_cal_p95_ms'),f('p95_ms'),
               f('over_budget_pct',2),format(int(z['full']),','),f('coverage_pct',2),
               f('sampled_pss_MiB',0),f('linux_build_s',1)]
        lines.append(' & '.join(cells)+r'\\')
    return '\\newcommand{\\budgetrows}{%\n'+'\n'.join(lines)+'%\n}\n'

if __name__=='__main__':
    table=check()
    tex=R/'paper/table4.tex'
    if '--render' in sys.argv:
        tex.write_text(render(table),encoding='utf8')
    if tex.read_text(encoding='utf8')!=render(table):
        raise ValueError('Table 4 is stale')
    print('PASS SCNet 8 cores, 823 rounds, 64 decisions, 37 comparisons, 3 paired builds and WSL contrast')
