"""Compare metadata and regenerate aggregate CSVs when requested."""
from pathlib import Path
import csv,hashlib,json,sys
R=Path(__file__).resolve().parents[1]
D=R/'checks/transfer'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(name):
    with (D/name).open() as f:return list(csv.DictReader(f))
def verify(replay):
    for key,h in json.loads((D/'manifest.json').read_text()).items():assert sha(R/key)==h,key
    assert len(read('matching.csv'))==48 and len(read('reader_rows.csv'))==116
    assert [int(x['n']) for x in read('reader.csv')]==[58,58,16,16,42,42]
    reader={(x['complete'],x['metric']):x for x in read('reader.csv')}
    all_f1=reader['all','F1']
    assert [round(float(all_f1[k]),2) for k in ('H','P','gap','lo','hi')]==[39.87,67.09,-27.22,-40.98,-13.43]
    assert [round(float(reader['all','EM'][k])*58/100) for k in ('H','P')]==[19,34]
    u,v=reader['H','F1'],reader['P','F1']
    assert [round(float(r['gap']),2) for r in (u,v)]==[15.08,-43.34]
    assert (int(u['H_better'])+int(v['P_better']),int(u['P_better'])+int(v['H_better']),int(all_f1['same']))==(26,1,31)
    assert sum(x['reason']=='length' for x in read('reader_rows.csv'))==2
    v=json.loads((D/'vectors.json').read_text())
    assert v['min_cosine']>.99999 and v['max_error']<1e-4 and v['samples']==32
    p={(x['study'],x['encoder'],x['basis'],x['repair']):x for x in read('repairs.csv')}
    assert len(p)==32
    fixed=[r for r in read('by_seed.csv') if (r['study'],r['encoder'],r['band'],r['pool'])==('wiki','e5','fixed','strict')]
    assert [int(r['n']) for r in fixed]==[1036]*3
    assert [int(r['H_R1_hits']) for r in fixed]==[1028]*3
    assert [int(r['P_R1_hits']) for r in fixed]==[1028,1027,1029]
    assert sum(int(r['gap']) for r in fixed)==-47
    assert [sum(int(r[k]) for r in fixed) for k in ('H_hits','P_hits')]==[15355,15294]
    for area,enc,basis,exp in [('wiki','e5','fixed',[-47,-48,-10,-11]),('wiki','e5','high',[-133,-105,-54,-25]),('enriched','e5','high',[-91,-22,-76,-8])]:
        assert [int(p[area,enc,basis,j]['total']) for j in ('native','rank1','rank2','both')]==exp
    assert [int(x['identical_pairs']) for x in read('collisions.csv')]==[991,985,985,985,0,985]
    assert [int(x['ties']) for x in read('ties.csv')]==[8,6,796,660]
    assert sum(x['H']=='NA' for x in read('matching.csv'))==4
    if replay:
        from transfer_common import W
        from score_transfer import evaluate
        from score_actual import score
        out=W/'replay';out.mkdir(exist_ok=True,parents=True)
        from tied_inputs import replay as tiecheck
        from transfer_repair import report
        evaluate(D,out);score(D,out);tiecheck(D,out);report(D,out)
        for name in ['matching','by_seed','summary','ties','reader','collisions','repairs','starts']:
            f=name+'.csv'
            assert sha(out/f)==sha(D/f),f
        print('PASS eight rebuilt transfer and answer tables')
    print('PASS transfer manifest, independent encoder check and actual answer denominators')
if __name__=='__main__':verify('--replayed' in sys.argv)
