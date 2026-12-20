"""Audit an SCNet placement receipt. With --archive, verify all 128,000 observations."""
import argparse,csv,hashlib,io,itertools,json,math,re,statistics,zipfile
from pathlib import Path
from statistics import geometric_mean as gm

D=Path(__file__).resolve().parent
SCRIPT='ca557545659377e53171e98c714abeafb0aa85162f436b1badab9d063199165a'
ARMS=[('E256','search'),('P48x200','search'),('E256','full'),('P48x200','full')]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def read_receipt(p,digest):
    assert __debug__ and sha(D/'scnet8_l3.sh')==SCRIPT
    assert len(digest)==64 and sha(p)==digest,'Receipt checksum differs'
    header,*lines=p.read_text('ascii').splitlines()
    if header.startswith('NO_MATCH '):raise SystemExit('No experiment: '+header)
    version,job,size,a,b,seed,zh=header.split()
    assert version=='L3v1' and job.isdigit() and seed=='17122027'
    assert sorted(a+b)==list('01234567') and len(a)==len(b)==4
    assert re.fullmatch(r'[a-f0-9]{64}',zh) and len(lines)==64
    groups=[tuple(map(int,g)) for g in [a,b]]
    receipts={}
    for k,line in zip(itertools.product(range(4),repeat=3),lines,strict=True):
        v=list(map(int,line.split()))
        assert len(v)==6 and min(v)>0
        c,i,t,ns,p95,span=v
        assert ns<=span*4 and 100*p95<=ns and t<=span*4+40_000_000
        receipts[k]=v
    return job,size,groups,zh,receipts

def verify_archive(path,r):
    import numpy as np
    from test_l3 import subset
    f=subset()
    job,size,groups,zh,rows=r
    assert sha(path)==zh
    with zipfile.ZipFile(path) as z:
        assert set(z.namelist())=={'run.json','latency.npy'} and z.testzip() is None
        raw=json.loads(z.read('run.json'))
        ns=np.load(io.BytesIO(z.read('latency.npy')),allow_pickle=False)
    assert ns.shape==(64,2000) and ns.dtype.kind=='i' and np.all(ns>0)
    assert raw['job']==job and raw['seed']==17122027 and 'Hygon C86 7285' in raw['model']
    assert groups==f['topology'](raw['topo']) and raw['topo'][0][2]==size
    for x in [raw['pre'],raw['post']]:
        assert x['node']==0 and x['affinity']==list(range(8)) and x['job']==job and 'bind:0' in x['policies']
        assert 'Partition=cdhctest' in x['allocation'] and 'NumCPUs=32' in x['allocation']
        assert 'OverSubscribe=NO' in x['allocation'] or 'OverSubscribe=EXCLUSIVE' in x['allocation']
    lanes=[]
    for k,row,times in zip(f['schedule'](),raw['rows'],ns,strict=True):
        rep,arm,idx,info,h,before,after=row
        assert k==(rep,arm,idx)
        for policy in (before,after):assert set(policy['governors'])=={'conservative'}
        cores=f['layouts'](groups,rep)[idx]
        assert [c[0] for c in info]==list(cores)
        name,mode=ARMS[arm]
        assert h==f['expected'][name][int(mode=='full')]
        assert f['stats'](info,times)==rows[k]
        order=np.random.default_rng(raw['seed']+rep).permutation(2000)
        for lane,(cpu,start,end,faults,(count,on,ran,cy,ins)) in enumerate(info):
            x=times[order[lane::4]]
            assert 0<x.sum()<=end-start and count==2 and faults==0
            lanes.append(dict(rep=rep,index=name,path=mode,layout='ABXY'[idx],lane=lane,cpu=cpu,
                            mean_us=x.mean()/1000,cpi=cy/ins,instructions_per_query=ins/500,
                            enabled_ns=on,running_ns=ran,cycles=cy,instructions=ins))
    print('PASS complete raw archive, placements, 256 worker groups, 64 output digests and 128000 times')
    return lanes

def compute(rows,groups):
    windows=[];pairs=[];summary=[]
    def metrics(v):
        c,i,t,ns,p95,span=v
        return dict(mean_ms=ns/2e9,cpi=c/i,p95_ms=p95/1e6,qps=2e12/span,
                    ins_per_query=i/2000,cycles_per_query=c/2000,cycles_per_enabled_ns=c/t)
    for arm,(name,path) in enumerate(ARMS):
        label=dict(setting=name,path=path)
        rp=[]
        for rep in range(4):
            left,right=[g[rep:]+g[:rep] for g in groups]
            sets=(left,right,left[:2]+right[2:],right[:2]+left[2:])
            m=[]
            for idx in range(4):
                v=metrics(rows[rep,arm,idx]);m.append(v)
                windows.append(dict(**label,rep=rep,placement='ABXY'[idx],cpus=' '.join(map(str,sets[idx])),**v))
            for key in m[0]:
                x,y=gm([a[key] for a in m[:2]]),gm([a[key] for a in m[2:]])
                ratio=y/x if key=='qps' else x/y
                line=dict(**label,rep=rep,metric=key,compact=x,split=y,ratio=ratio)
                rp.append(line);pairs.append(line)
        for key in m[0]:
            block=[l for l in rp if l['metric']==key]
            v=[l['ratio'] for l in block]
            x,y=(gm(l[t] for l in block) for t in ('compact','split'))
            r=gm(v)
            assert len(v)==4 and math.isclose(r,y/x if key=='qps' else x/y)
            summary.append(dict(**label,metric=key,compact=x,split=y,ratio=r,
                        split_change_pct=100*(y/x-1),ratio_min=min(v),ratio_max=max(v),rounds_above_one=sum(i>1 for i in v)))
    return windows,pairs,summary

def encode(records):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=records[0],lineterminator='\n')
    w.writeheader()
    for r in records:w.writerow({k:format(v,'.9f') if isinstance(v,float) else v for k,v in r.items()})
    return buf.getvalue().encode('ascii')
def main():
    if not __debug__:raise ValueError('Run with assertions enabled')
    ap=argparse.ArgumentParser()
    ap.add_argument('receipt',type=Path)
    ap.add_argument('sha256')
    ap.add_argument('--archive',type=Path)
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    ret=read_receipt(args.receipt,args.sha256)
    job,size,groups,zh,rows=ret
    print('PASS receipt',job,size,groups,len(rows),'windows. Archive digest',zh)
    windows,pairs,report=compute(rows,groups)
    records={'windows.csv':windows,'pairs.csv':pairs,'effects.csv':report}
    if args.archive:records['cores.csv']=verify_archive(args.archive,ret)
    out=D/('placement-'+job)
    if args.write:out.mkdir(exist_ok=True)
    for name,items in records.items():
        p=out/name
        content=encode(items)
        if args.write and not p.exists():p.write_bytes(content)
        assert p.read_bytes()==content
    print('setting path metric compact split ratio split_change_pct min max n_above_one')
    for r in report:
        if r['metric']=='cycles_per_query':continue
        print(' '.join(str(round(v,5)) if isinstance(v,float) else str(v) for v in r.values()))
    print('PASS paired placement contrasts')
if __name__=='__main__':main()
