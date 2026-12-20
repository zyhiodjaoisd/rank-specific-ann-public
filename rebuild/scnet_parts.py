"""Recreate the five SCNet transfer ZIPs directly from the verified rebuild."""
from pathlib import Path
import hashlib, io, json, zipfile
from shared import HERE, check, read, sha
from scnet import reference

def entries(job, group, files):
    if group in ('v1','v2'):
        source=job/'fp32.npy'
        length=source.stat().st_size//2
        yield 'docs.npy.'+group,source,0 if group=='v1' else length,length
        return
    yield group+'_order.npy',job/(group+'_order.npy'),0,None
    yield group+'_reference.npz',reference(job,int(group)),0,None
    for arm in 'CDE':
        yield group+'_'+arm+'.index.head',job/(group+'_'+arm+'.head'),0,None
    yield group+'_P.index',job/(group+'_P.index'),0,None
    if group=='11':
        for name in ['config.json','build.json','exact.npy','fp32_q.npy','gold.npy','graph.json',
                     'neighbors.i32','offsets.npy','rows.json']:
            data=job/name
            if name in ('config.json','build.json'):data=HERE/'scnet_records'/name
            if name=='graph.json':
                data=json.dumps({k:files[k]['sha256'] for k in ('offsets.npy','neighbors.i32')}).encode()
            yield name,data,0,None

def write_part(target,items):
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name,data,start,length in items:
            with (io.BytesIO(data) if isinstance(data,bytes) else data.open('rb')) as src,z.open(name,'w') as dst:
                src.seek(start)
                remaining=length
                while remaining is None or remaining:
                    chunk=src.read(8<<20 if remaining is None else min(remaining,8<<20))
                    if not chunk:
                        check(remaining is None,'short input '+name)
                        break
                    dst.write(chunk)
                    if remaining is not None:remaining-=len(chunk)

def pack(job,files,out):
    spec=read(HERE.parent/'protocols/scnet8/transfer.json')
    seen={};total=0
    for group in ('11','23','37','v1','v2'):
        name='scnet8-'+group+'.zip'
        target=out/name if out else io.BytesIO()
        write_part(target,entries(job,group,files))
        if out:
            seen[name]=sha(target)
            total+=target.stat().st_size
        else:
            seen[name]=hashlib.sha256(target.getbuffer()).hexdigest()
            total+=target.getbuffer().nbytes
            target.close()
        check(seen[name]==spec['hashes'][name],('ZIP byte mismatch. Use the pinned Windows compression stack or direct --dest',name,seen[name]))
        print('PASS ZIP',name,flush=True)
    check(total==spec['transfer_bytes'] and seen==spec['hashes'],'transfer inventory')
    return dict(bytes=total,materialized=bool(out),hashes=seen)
