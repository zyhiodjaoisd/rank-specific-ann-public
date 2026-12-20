"""Assemble the historical fvecs byte stream without a second GPU vector store."""
from pathlib import Path
import hashlib, os, shutil, subprocess
import numpy as np
from shared import HERE, PINS, check, verify, put

def gpu(a,mode,n):
    check(a.cuda_python,'--cuda-python is required')
    env=os.environ.copy()
    for k in ('PYTHONPATH','CUBLAS_WORKSPACE_CONFIG','NVIDIA_TF32_OVERRIDE'):env.pop(k,None)
    env['CUDA_CACHE_PATH']=str(a.job/'cuda_cache')
    cmd=[a.cuda_python,'-B','-u',HERE/'half_bge.py',a.job,mode]
    if mode=='wiki':cmd.append(a.out/'external2/tokens.npy')
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,env=env) as proc:
        try:
            for i in range(0,n,10000):
                rows=min(10000,n-i)
                data=proc.stdout.read(rows*384*4)
                check(len(data)==rows*384*4,'short GPU output')
                yield np.frombuffer(data,dtype='f4').reshape(rows,384)
            check(proc.stdout.read(1)==b'' and proc.wait()==0,'GPU worker failed')
        finally:
            if proc.poll() is None:proc.kill()

def cpu(a,model,sample):
    import duckdb
    from tokenizers import Tokenizer
    from concurrent.futures import ThreadPoolExecutor
    from transfer_inputs import corpus
    from history import encode
    for f in ('tokenizer.json','validation.parquet'):verify(a.raw/f,PINS['sources'][f]['sha256'])
    texts=[t for i,t in corpus(a.job) if i<100000]
    with duckdb.connect(config={'threads':1}) as db:
        texts.extend('Represent this sentence for searching relevant passages: '+q for q, in db.execute(
           'select question from read_parquet(?) order by id limit 96',[str(a.raw/'validation.parquet')]).fetchall())
    tok=Tokenizer.from_file(str(a.raw/'tokenizer.json'))
    tok.enable_truncation(max_length=256)
    tok.enable_padding()
    def batch(start):
        chunk=texts[start:start+256]
        order=sorted(range(256),key=lambda i:len(chunk[i]))
        v=np.empty((256,384),'f4')
        for j in range(0,256,8):
            ix=order[j:j+8]
            ids=np.array([r.ids for r in tok.encode_batch([chunk[k] for k in ix])],dtype='i8')
            v[ix]=encode(model,ids)
        return start,(v/np.linalg.norm(v,axis=1,keepdims=True))[:100000-start]
    with ThreadPoolExecutor(4) as pool:
        yield from pool.map(batch,[0,99840] if sample else range(0,100000,256))

def build(a,model,expected):
    dest=a.out/'base.100M.fvecs'
    target=a.out/'base.partial'
    sample=a.sample
    if sample:
        src=a.vectors or dest
        verify(src,expected)
        old=np.memmap(src,'f4','r',shape=(1000000,385))[:,1:]
    h=hashlib.sha256()
    if not (a.verify_only or sample):
        check(not dest.exists() and shutil.disk_usage(a.out).free>1800000000,'new path with 1.8 GB required')
    from contextlib import nullcontext
    total=0
    with (nullcontext() if a.verify_only or sample else target.open('xb')) as stream:
        def add(i,v):
            nonlocal total
            check(v.dtype==np.float32 and np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5),'normalization')
            if sample:check(np.array_equal(v,old[i:i+len(v)]),('mixed block mismatch',i))
            else:check(i==total,'document order')
            buf=np.empty((len(v),385),'i4')
            buf[:,0]=384
            buf[:,1:]=v.view('i4')
            h.update(buf)
            if stream is not None:stream.write(buf)
            total+=len(v)
            if i%100000==0 or sample:print('mixed block',i,len(v),flush=True)
        for i,v in cpu(a,model,sample):add(i,v)
        for j,v in enumerate(gpu(a,'sample' if sample else 'mixed',20000 if sample else 900000)):
            add([100000,990000][j] if sample else 100000+j*10000,v)
    if sample:check(total==20416,'sample')
    else:
        check(total==1000000 and h.hexdigest()==expected,('mixed vector drift',h.hexdigest()))
        if not a.verify_only:target.rename(dest)
    put(a.out/('sample.json' if sample else 'vectors.json'),dict(rows=total,sample=sample,stream_sha=h.hexdigest(),
        stored=not (a.verify_only or sample)))
    print('PASS mixed vectors',total,flush=True)
