"""Recompute the claims about job 193304. Add --replayed for per-request checks."""
import argparse,hashlib,subprocess,sys
from pathlib import Path
from analyze_l3 import read_receipt,verify_archive,compute,encode

root=Path(__file__).resolve().parent
d=root/'placement-193304'
def run(raw):
    if not __debug__:raise RuntimeError('Remove -O')
    pins=root/'manifest.sha256'
    assert hashlib.sha256(pins.read_bytes()).hexdigest()=='a1621dbb06e208d06131fbf8aa5f18e2e61e36c86fde4ee816f2eea4d8cf0838'
    for line in pins.read_text('ascii').splitlines():
        h,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    log=(d/'rq3-l3-193304.txt').read_text('ascii').splitlines()
    assert log[-1]=='L3_COMPLETE 64 128000'
    typ,h,n=log[-2].split()
    receipt=d/'scnet8-l3-193304.txt'
    assert typ=='PLACEMENT_RECEIPT' and receipt.stat().st_size==int(n)
    metadata=read_receipt(receipt,h)
    job,size,groups,zh,rows=metadata
    assert (job,size,groups)==('193304','8192K',[(0,1,2,3),(4,5,6,7)])
    archive=d/'scnet8-l3-193304.zip'
    assert log[-3]==f'L3_ARCHIVE {zh} {archive.stat().st_size}'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==zh
    reported={}
    for line in log:
        if line.startswith('L3_WINDOW '):
            k,*vs=map(int,line.split()[1:])
            assert k==len(reported)+1
            reported[tuple(vs[:3])]=vs[3:]
    assert reported==rows
    windows,pairs,summary=compute(rows,groups)
    for name,table in [('windows',windows),('pairs',pairs),('effects',summary)]:
        assert encode(table)==(d/(name+'.csv')).read_bytes(),name
    if raw:
        subprocess.run([sys.executable,'-B',str(root/'test_contrasts.py')],check=True)
        assert encode(verify_archive(archive,metadata))==(d/'cores.csv').read_bytes()
    by={(r['setting'],r['path'],r['metric']):r for r in summary}
    for s,lat,cpi,compact,split in [('E256',-11.46,-10.64,5.450,4.991),('P48x200',-0.75,-0.55,5.270,5.205)]:
        for m,v in [('mean_ms',lat),('cpi',cpi)]:
            r=by[s,'search',m]
            assert round(r['split_change_pct'],2)==v and r['rounds_above_one']==4
        r=by[s,'full','p95_ms']
        assert round(r['compact'],3)==compact and round(r['split'],3)==split
    observed={(r['setting'],r['rep'],r['placement']):r for r in windows if r['path']=='full'}
    for rep in range(4):
        for pos in 'ABXY':
            e,p=(observed[s,rep,pos] for s in ['E256','P48x200'])
            assert e['cpus']==p['cpus']
            assert (e['p95_ms']-p['p95_ms'])*(1 if pos in 'AB' else -1)>0
    contrasts={(r['setting'],r['rep'],r['metric']):r for r in pairs if r['path']=='full'}
    for rep in range(4):
        for m in ['p95_ms','qps']:
            e,p=(contrasts[s,rep,m] for s in ['E256','P48x200'])
            assert e['compact']>p['compact']
            assert e['split']<p['split'] if m=='p95_ms' else e['split']>p['split']
    print('PASS placement 193304, all 64 windows, P95 ordering in 16 layouts and 4 paired rounds')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--replayed',action='store_true')
    run(ap.parse_args().replayed)
