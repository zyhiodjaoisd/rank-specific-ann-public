"""Verify the rendered paper and independently reconstruct its plotted observations."""
from pathlib import Path
import csv,hashlib,json,zipfile,xml.etree.ElementTree as ET
from math import isclose
ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'paper/fig'
if not __debug__:raise RuntimeError('Run without -O')
def read(key):
    with (ROOT/'checks'/(key+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def verify():
    pins=json.loads((F/'manifest.json').read_bytes())
    for fn,h in pins.items():
        path=(ROOT/fn).resolve()
        assert path.is_relative_to(ROOT) and digest(path)==h,fn
    for stem in ('pipeline','pipeline-zh','contrasts','rank_effect','ranks','fig5'):
        for ext in ('.pdf','.png','.svg','_preview.png'):
            assert 'paper/fig/'+stem+ext in pins
    with zipfile.ZipFile(F/'pipeline.pptx') as z:
        for k in (1,2):
            s=ET.fromstring(z.read(f'ppt/slides/slide{k}.xml'))
            groups=s.findall('.//{*}grpSp')
            titles={g.find('./{*}nvGrpSpPr/{*}cNvPr').get('name') for g in groups}
            assert len(groups)==len(titles)==10 and {'04  Title graph','08  Restore-1'}<=titles
            assert not s.findall('.//{*}pic') and len(s.findall('.//{*}cxnSp'))>=20
            assert len(s.findall('.//{*}rPr[@baseline="-23000"]'))>=17
    pairs={(r['arm'],r['basis'],r['seed']):r for r in read('pairs') if r['pool']=='holdout'}
    count=missing=0
    for r in read('intervals_pp'):
        a,b=r['arm'],r['basis']
        if r['metric']!='full' or not ((a in list('ABCDE') and b=='fixed') or
            (a in ('D','E') and b in ('low','mid','high'))):continue
        for seed in ('11','23','37'):
            pair=pairs.get((a,b,seed))
            v=r['s'+seed]
            if v=='NA':
                assert pair is None and b=='mid' and seed!='11'
                missing+=1
                continue
            assert int(pair['n'])==2000
            assert isclose(float(v),(int(pair['H_full'])-int(pair['P_full']))/20)
            if a=='E' and b in ('fixed','high'):
                assert pair['H']=='H256' and pair['P']==('P24x100' if b=='fixed' else 'P128x400')
            count+=1
    assert (count,missing)==(29,4)
    diff=[]
    for row in read('intervals'):
        if row['H']=='' or row['P']=='':continue
        n=int(row['H'])-int(row['P'])
        assert n==-int(row['net'])
        x=n*100/int(row['n'])
        assert abs(x+float(row['diff']))<.00001 and -float(row['hi'])<=x<=-float(row['lo'])
        diff.append(n)
    assert diff==[-28,-1,-29,-8,1,-5,203,128,176]
    ranks=[r for r in read('positions') if (r['arm'],r['basis'],r['pool'])==('E','high','holdout')]
    for k,(ann,gap) in enumerate(zip([1661,775,257,133,94],[-92,9,60,39,63]),1):
        subset=[q for q in ranks if int(q['rank'])==k]
        assert len(subset)==3 and {int(q['annotated']) for q in subset}=={ann}
        assert sum(int(q['H_only'])-int(q['P_only']) for q in subset)==gap
    front=read('scnet8/summary/frontier')
    op=read('scnet8/summary/operating_points')
    for axis,w,sign in [('r5_pct','1',1),('p95_ms','1',-1),('qps','8',1),('sampled_pss_MiB','1',-1)]:
        data=[r for r in front if r['axis']==axis and r['workers']==w]
        key=lambda r:(r['setting'],r['mode'])
        ref={key(r):r for r in op if r['workers']==w and r['seed']=='11' and r['family']!='Flat'}
        assert len(ref)==len(data)==(39 if w=='8' else 33)
        assert {key(r) for r in data}==set(ref)
        for r in data:
            assert all(r[k]==v for k,v in ref[key(r)].items())
            x,y=sign*float(r[axis]),int(r['full'])
            assert isclose(float(r['coverage_pct']),y/20)
            dom=any(sign*float(t[axis])>=x and int(t['full'])>=y and
                    (sign*float(t[axis])>x or int(t['full'])>y) for t in ref.values())
            assert bool(int(r['frontier']))== (not dom)
    print('PASS figures: two editable slides, 29 effects + 4 NA, 9 interventions, 5 ranks and 138 panel points')
if __name__=='__main__':verify()
