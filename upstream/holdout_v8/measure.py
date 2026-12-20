"""Query-side experiment. Route before title expansion without reading support labels."""
import os
for k in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"]:os.environ[k]="1"
import sys,platform,time,gc,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np,faiss
from rule import decide,best,merge
p=Path(__file__).resolve().parent;root=p.parent;kit=root/"revision_eab_v6/kit"
sys.path.insert(0,str(kit/"live"))
from retrain import inputs
from path_expand import expand
from common import sha
from time import perf_counter_ns as now
for line in (p/"lock.sha256").read_text().splitlines():
    h,f=line.split("  ");assert sha(p/f)==h
for f,h in json.loads((p/"sample.sha256.json").read_text()).items():assert sha(p/f)==h
a=SimpleNamespace(external=root/"ae_v51/work/external",vectors=root/"ae_v51/work/main/base.100M.fvecs",data=root/"ae_v51/staging")
faiss.omp_set_num_threads(1)
def run(tag):
    q=np.load(p/(tag+"_q.npy"));n=len(q)
    files=[a.vectors.parent/"real1m.index",root.parents[1]/"paired_ivf800_v1/pq.index"] if tag=="main" else [p/"h.index",p/"p.index"]
    hashes=[sha(f) for f in files]
    if tag=="main":
        ref=json.loads((kit/"rebuild/million_hashes.json").read_text())
        assert all(h==ref[f.name] for f,h in zip(files,hashes))
    print("loading",tag,n,flush=True)
    docs,_,graph=inputs(a,tag)
    h,r=[faiss.read_index(str(f)) for f in files]
    assert h.ntotal==r.ntotal==len(docs)
    h.hnsw.efSearch=256;r.nprobe=24
    print("indexes loaded",tag,flush=True)
    def native(x,v,mode):
        left=right=None
        if mode!=1:left=h.search(x,5)[1][0]
        if mode!=0:
            raw=r.search(x,100)[1][0]
            right=raw[np.argsort(-(docs[raw]@v))[:5]]
        return left,right
    def order(z,v):
        s=docs[z]@v;ix=np.argsort(-s)
        return z[ix],s[ix]
    def route(left,right,v,mode):
        if mode==0:return left
        if mode==1:return right
        if mode==4:return merge(left,right,docs,v)
        a,sh=order(left,v);b,sp=order(right,v)
        j=decide(a,b,sh,sp) if mode==2 else best(sh,sp)
        return right if j==1 else left
    def path(z,v):return expand(z,v,2,graph,docs)[0][:15]
    raw5=np.empty((n,2,5),int);ranked=np.empty_like(raw5)
    sims=np.empty((n,2,5),np.float32)
    paths=np.full((n,5,15),-1,int);trig=np.empty(n,int)
    choice=np.empty((n,2),int)
    predicted=[]
    for i,v in enumerate(q):
        left,right=native(q[i:i+1],v,2)
        raw5[i]=[left,right]
        for j,z in enumerate((left,right)):
            ranked[i,j],sims[i,j]=order(z,v)
        trig[i]=decide(*ranked[i],*sims[i])
        choice[i]=max(0,trig[i]),best(*sims[i])
        batch=[]
        for j in range(5):
            bag=route(left,right,v,j);ids=path(bag,v)
            paths[i,j,:len(ids)]=ids
            batch.append(ids)
        assert batch[2]==batch[choice[i,0]] and batch[3]==batch[choice[i,1]]
        predicted.append(batch)
    assert raw5.min()>=0 and np.all(np.diff(np.sort(raw5),axis=2)>0)
    assert np.isfinite(sims).all()
    print(tag,"all paths warm",len(graph),flush=True)
    original_size=len(graph)
    ns=np.zeros((3,n,5,2),np.int64)
    orders=np.zeros((3,n,5),np.int8)
    for t in range(3):
        rng=np.random.default_rng(16122026+t)
        start=now()
        for i in rng.permutation(n):
            v=q[i];x=q[i:i+1]
            order_methods=rng.permutation(5);orders[t,i]=order_methods
            for m in order_methods.tolist():
                t0=now()
                left,right=native(x,v,m)
                t1=now()
                bag=route(left,right,v,m)
                result=path(bag,v)
                t2=now()
                assert result==predicted[i][m]
                if left is not None:assert np.array_equal(left,raw5[i,0])
                if right is not None:assert np.array_equal(right,raw5[i,1])
                ns[t,i,m]=(t1-t0,t2-t0)
        assert len(graph)==original_size
        print(tag,t,round((now()-start)/1e9,2),"s",flush=True)
    np.savez_compressed(p/(tag+"_run.npz"),raw5=raw5,ranked=ranked,sims=sims,paths=paths,trigger=trig,choice=choice,ns=ns,orders=orders)
    info=dict(python=platform.python_version(),numpy=np.__version__,faiss=faiss.__version__,system=platform.system(),cpu=platform.processor(),threads=faiss.omp_get_max_threads(),index_sha=hashes,query_sha=sha(p/(tag+"_q.npy")),script_sha=sha(Path(__file__)),sample_sha=sha(p/"sample.sha256.json"))
    (p/(tag+"_environment.json")).write_text(json.dumps(info,indent=2))
for tag in ("main","external"):
    run(tag);gc.collect()

