"""Check decision anchors and verify all numerical outputs upon offline replay."""
import csv,hashlib,json,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
D=R/'checks/boundaries'
if not __debug__:raise RuntimeError('Run without -O')
def rows(name):
    with (D/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def verify():
    pins=json.loads((D/'manifest.json').read_bytes())
    for fn,h in pins.items():
        p=(R/fn).resolve()
        assert p.is_relative_to(R) and hashlib.sha256(p.read_bytes()).hexdigest()==h,fn
    x=rows('performance')
    def entry(w,tag,rule):
        r=[v for v in x if v['workers']==str(w) and v['tag']==tag and v['rule']==rule]
        assert len(r)==1
        return r[0]
    for w,tag,winner,loser,gain in [(8,'4ms','P24x100','D64',144),(8,'MergeP95','P64x200','E128',50),
                                     (4,'MergeP95','P48x100','E256',-39)]:
        a,b=entry(w,tag,'Recall1'),entry(w,tag,'Recall5')
        assert (a['choice'],b['choice'],int(a['gain']))==(winner,loser,gain)
        assert a['met']==b['met']=='1' and a['stable_folds']=='5' and int(b['stable_folds'])==(5 if w==8 else 4)
    omit=next(r for r in rows('omit_round') if r['workers']=='4' and r['tag']=='MergeP95' and r['rule']=='Recall5')
    assert [omit['omit'+str(i)] for i in range(5)]==['E256']*4+['E128']
    assert [int(r['n']) for r in rows('joint') if r['seed']=='pooled' and r['first_hit']=='0']==[181,89]
    assert [r['setting'] for r in rows('flat') if r['match']=='1']==['F96']*3
    assert len(rows('disagreements'))==192
    if '--replayed' in sys.argv:
        out=R/'work/boundary-summary'
        subprocess.run([sys.executable,'-B',str(R/'tools/boundaries.py')],check=True)
        for p in sorted(D.glob('*.csv')):
            assert (out/p.name).read_bytes()==p.read_bytes(),p.name
    print('PASS concurrent choices, joint failures, IVF-Flat and intervention traces')
if __name__=='__main__':verify()
