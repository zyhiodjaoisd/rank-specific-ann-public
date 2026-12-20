"""Recreate the 28 historical SCNet inputs from a strict three-seed rebuild."""
from pathlib import Path
import argparse, hashlib, io, json, os, shutil, tempfile
import numpy as np
from shared import HERE, separate, check, read, sha, verify, put

ROOT=HERE.parent
MANIFEST=ROOT/'upstream/scnet8/manifest.json'
TOTAL=17_477_628_904
SEEDS=(11,23,37)
SELECT=np.r_[0:358,1558:3558]
def reference(job,seed):
    arrays={}
    for arm in 'CDEP':
        with np.load(job/f'{seed}_{arm}_eval.npz',allow_pickle=False) as z:
            # Preserve historical write order. The low E scan was appended later.
            names=['H128','H256','H512','H1024','H2048']
            if arm=='E': names+=['H16','H24','H32','H48','H64','H96']
            if arm=='P': names=['P24x100','P48x100','P64x200','P128x400']
            for key in names:
                label=key if arm=='P' else arm+key[1:]
                arrays[label+'_paths']=z[key+'_paths'][0,SELECT]
                arrays[label+'_ids']=z[key+'_ids'][SELECT]
    f=io.BytesIO()
    np.savez_compressed(f,**arrays)
    return f.getvalue()

def chunks(p):
    with p.open('rb') as f:
        while b:=f.read(4<<20): yield b

def hnsw(head,docs,order):
    yield from chunks(head)
    for i in range(0,len(order),8192):yield docs[order[i:i+8192]]

def emit(name,blocks,expected,out):
    check(name in expected and Path(name).name==name,name)
    h=hashlib.sha256()
    size=0
    from contextlib import nullcontext
    with ((out/name).open('xb') if out else nullcontext()) as f:
        for data in blocks:
            h.update(data)
            size+=memoryview(data).nbytes
            if f is not None:f.write(data)
    check(h.hexdigest()==expected[name],('SCNet identity mismatch',name,h.hexdigest()))
    return {'bytes':size,'sha256':h.hexdigest()}

def generate(job,out):
    verify(MANIFEST,'f387299a5dfabf4eb88e4d90b151088c65c58a879e8e17fef0c9c509c7c2e41f')
    expected=read(MANIFEST)
    files={}
    def add(name,blocks):
        check(name not in files,name)
        files[name]=emit(name,blocks,expected,out)
    # These two frozen records include old build clocks and memory figures.
    # They are not estimates of resource use for the rebuilt indexes.
    for name in ('build.json','config.json'):
        add(name,chunks(HERE/'scnet_records'/name))
    for name in ('fp32_q.npy','gold.npy','rows.json','exact.npy','offsets.npy','neighbors.i32'):
        add(name,chunks(job/name))
    add('graph.json',[json.dumps({k:files[k]['sha256'] for k in ('offsets.npy','neighbors.i32')}).encode()])
    add('docs.npy',chunks(job/'fp32.npy'))
    docs=np.load(job/'fp32.npy',mmap_mode='r')
    check(docs.shape==(1000000,384) and docs.dtype==np.float32 and docs.flags.c_contiguous,'docs')
    for seed in SEEDS:
        order_name=f'{seed}_order.npy'
        add(order_name,chunks(job/order_name))
        order=np.load(job/order_name,allow_pickle=False)
        add(f'{seed}_reference.npz',[reference(job,seed)])
        add(f'{seed}_P.index',chunks(job/f'{seed}_P.index'))
        for arm in 'CDE':
            tag=f'{seed}_{arm}'
            add(tag+'.index',hnsw(job/(tag+'.head'),docs,order))
        print('PASS rebuilt SCNet inputs for',seed,flush=True)
    total=sum(x['bytes'] for x in files.values())
    check(len(files)==28 and set(files)==set(expected) and total==TOTAL,'incomplete input set')
    return dict(files=files,total_bytes=total,materialized=bool(out),archived_metadata=['config.json','build.json'],
                reconstruction='strict original host inputs',hardware_remeasured=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('job',type=Path)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--parts',type=Path,help='write the five verified transfer ZIPs in a new directory')
    mode.add_argument('--verify-parts',action='store_true',help='hash each generated ZIP in memory')
    mode.add_argument('--dest',type=Path,help='new data directory. Default verifies the byte stream without writing it')
    ap.add_argument('--report',type=Path)
    a=ap.parse_args()
    job=a.job.resolve()
    if a.report:
        check(not a.report.exists() and not a.report.is_symlink(),'report must be new')
    if a.dest or a.parts:
        d=(a.dest or a.parts).absolute()
        separate(d,job)
        check(not d.exists() and not d.is_symlink(),'destination must be new')
        required=TOTAL+3*1024**3 if a.dest else 3500000000
        check(shutil.disk_usage(d.parent).free>=required,('insufficient free space, bytes required',required))
        with tempfile.TemporaryDirectory(dir=d.parent) as tmp:
            work=Path(tmp)/'data'
            work.mkdir()
            if a.parts:
                from scnet_parts import pack
                result=generate(job,None)
                result['transfer']=pack(job,result['files'],work)
            else:result=generate(job,work)
            check(not d.exists() and not d.is_symlink(),'destination appeared')
            work.rename(d)
    else:
        result=generate(job,None)
        if a.verify_parts:
            from scnet_parts import pack
            result['transfer']=pack(job,result['files'],None)
    if a.report:
        with a.report.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print('PASS 28 SCNet inputs',TOTAL,'bytes','materialized' if a.dest else 'streamed')
if __name__=='__main__': main()
