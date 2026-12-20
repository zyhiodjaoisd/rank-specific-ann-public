"""Fixed input contract for paired build 11. Windows, Python 3.14."""
import sys,hashlib,json,time,os,platform,ctypes,shutil
from pathlib import Path
import numpy as np,faiss
p=Path(__file__).resolve().parent
root=p.parent
src=root/'ae_v51/work/main/base.100M.fvecs'
kit=root/'revision_eab_v6/kit'
def read(f):return json.loads(f.read_text(encoding="utf-8-sig"))
cfg=read(p/'config.json')
out=p/'seed11';out.mkdir(exist_ok=True)
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def commit(f,obj):
    tmp=f.with_suffix('.stage')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    tmp.replace(f)
def save(f,**kw):
    tmp=f.with_suffix('.stage.npz')
    np.savez_compressed(tmp,**kw)
    tmp.replace(f)
def dbq(kind):
    if kind=='mixed':
        assert sha(src)==read(p/'input.json')['hashes'][src.name]
        db=np.memmap(src,np.float32,'r').reshape(1000000,385)[:,1:]
        assert sha(p/'mixed_q.npy')==read(p/'input.json')['hashes']['mixed_q.npy']
    else:
        ready=read(p/'fp32_ready.json')
        assert sha(p/'fp32.npy')==ready['db'] and sha(p/'fp32_q.npy')==ready['queries']
        db=np.load(p/'fp32.npy',mmap_mode='r')
    q=np.load(p/(kind+'_q.npy'))
    assert q.shape==(3558,384) and db.shape==(1000000,384)
    return db,q
def peak():
    from ctypes import wintypes as w
    class Counts(ctypes.Structure):
        _fields_=[('cb',w.DWORD),('faults',w.DWORD)]+[(k,ctypes.c_size_t) for k in ['peak','ws','a','b','c','d','e','f']]
    c=Counts();c.cb=ctypes.sizeof(c)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),c.cb)
    return c.peak
def check():
    assert __debug__ and sys.version_info[:3]==(3,14,5) and faiss.__version__=='1.16.0' and np.__version__=='2.4.6'
    for n,h in read(p/'inputs.lock.json').items():assert sha(p/n)==h,n
def log(*a):print(time.strftime('%Y-%m-%d %H:%M:%S'),*a,flush=True)
def complete(a):
    gold=np.load(p/'gold.npy')
    return ((gold<0)|(a[:,:,None]==gold[:,None,:]).any(1)).all(1)

