import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import faiss,numpy as np,json,hashlib,time
from pathlib import Path
p=Path(__file__).resolve().parent
kit=p.parent/"revision_eab_v6/kit"
e=p.parent/"ae_v51/work/external/external2"
f=e/"vectors.npy"
assert hashlib.file_digest(f.open("rb"),"sha256").hexdigest()==json.loads((kit/"rebuild/hashes.json").read_text())["external2/vectors.npy"]
v=np.load(f);db=v[:100000];qs=v[100000:]
faiss.omp_set_num_threads(1)
h=faiss.IndexHNSWFlat(384,16,faiss.METRIC_INNER_PRODUCT)
h.hnsw.efConstruction=40;h.hnsw.efSearch=256
h.add(db)
print("H ready",flush=True)
faiss.omp_set_num_threads(6)
ivf=faiss.IndexIVFFlat(faiss.IndexFlatIP(384),384,1024,faiss.METRIC_INNER_PRODUCT)
ivf.cp.seed=1312;ivf.cp.niter=15;ivf.cp.spherical=True
train=db[np.sort(np.random.default_rng(13122026).choice(len(db),65536,replace=False))]
ivf.train(train)
coarse=faiss.clone_index(ivf.quantizer)
r=faiss.IndexIVFPQ(coarse,384,1024,48,8,faiss.METRIC_INNER_PRODUCT)
r.pq.cp.seed=1312;r.pq.cp.niter=15;r.train(train);r.add(db);r.nprobe=24
x=np.load(kit/"sensitivity/external_input.npz")
a=h.search(qs,5)[1];b=r.search(qs,100)[1]
b=np.stack([z[np.argsort(-(db[z]@q))[:5]] for z,q in zip(b,qs)])
print("old H/P mismatching rows",np.any(a!=x["h5"],1).sum(),np.any(b!=x["rd"][:,:5],1).sum())
assert np.array_equal(a,x["h5"]) and np.array_equal(b,x["rd"][:,:5])
for key,idx in [("h",h),("p",r)]:faiss.write_index(idx,str(p/(key+".index")))
print("verified")
