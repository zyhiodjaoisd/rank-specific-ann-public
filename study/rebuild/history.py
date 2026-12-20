"""Original-order arms A (mixed BGE), B (FP32 BGE) and the mixed refined PQ."""
import argparse, os, sys, hashlib, csv, subprocess
from pathlib import Path
from shared import HERE, separate, PINS, read, put, check, verify, save_array, sha
PIN=read(HERE/'history_pins.json')

def session(raw):
    import onnxruntime as ort
    verify(raw/'bge.onnx',PINS['sources']['bge.onnx']['sha256'])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    return ort.InferenceSession(str(raw/'bge.onnx'),opts,providers=['CPUExecutionProvider'])

def encode(model,ids):
    import numpy as np
    data=dict(input_ids=ids,attention_mask=(ids!=0).astype('i8'),token_type_ids=np.zeros_like(ids))
    return model.run(None,{i.name:data[i.name] for i in model.get_inputs()})[0][:,0,:]

def queries(a):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    model=session(a.raw)
    p=a.job/'tokens/queries.npy'
    verify(p,PINS['inputs']['queries.npy'])
    def single(row):
        v=encode(model,row[row!=0][None].astype('i8'))[0]
        return v/np.linalg.norm(v)
    with ThreadPoolExecutor(3) as pool:q=np.stack(list(pool.map(single,np.load(p))))
    save_array(a.out/'mixed_q.npy',q,PIN['q'])
    print('PASS mixed BGE queries',len(q),flush=True)

def vectors(a):
    import mixed
    mixed.build(a,session(a.raw),PIN['db'])

def mixed_arrays(a):
    import numpy as np
    src=a.vectors or a.out/'base.100M.fvecs'
    verify(src,PIN['db'])
    verify(a.out/'mixed_q.npy',PIN['q'])
    return np.memmap(src,np.float32,'r',shape=(1000000,385))[:,1:],np.load(a.out/'mixed_q.npy')

def exact(a):
    import numpy as np
    from exact import top16
    from indexes import digest
    docs,q=mixed_arrays(a)
    v=np.ascontiguousarray(docs,dtype='f8')
    y=q.astype('f8')
    ids=np.empty((len(q),16),np.int32)
    scores=np.empty(ids.shape,np.float64)
    for j in range(0,len(q),128):
        sim=y[j:j+128]@v.T
        for i,row in enumerate(sim,j):
            ix=top16(row)
            ids[i]=ix
            scores[i]=row[ix]
        del sim
        if j%1024==0:print('mixed exact',j,flush=True)
    check([digest(ids),digest(scores)]==PIN['exact'],'mixed float64 reference')
    np.savez_compressed(a.out/'mixed_exact.npz',ids=ids,scores=scores)
    print('PASS mixed exact IDs and scores',len(ids),flush=True)

def serialized(h):
    import faiss
    sig=hashlib.sha256()
    def write(buf):
        sig.update(buf)
        return len(buf)
    writer=faiss.PyCallbackIOWriter(write,4<<20)
    faiss.write_index(h,writer)
    del writer
    return sig.hexdigest()

def build(a,seed,arm):
    import numpy as np, faiss
    from indexes import arrays, train_pq, digest
    from evaluate import Graph, search, two_hop, metrics, POOLS
    tag=f'{seed}_{arm}'
    ref=PIN[tag]
    docs,q=arrays(a.job) if arm=='B' else mixed_arrays(a)
    verify(a.job/'gold.npy',PINS['inputs']['gold.npy'])
    gold=np.load(a.job/'gold.npy')
    with np.load(a.job/'fp32_exact.npz' if arm=='B' else a.out/'mixed_exact.npz') as z:ids=z['ids']
    check(digest(ids)==(PINS['exact_ids'] if arm=='B' else PIN['exact'][0]),'exact IDs')
    threads=6 if arm=='P' else 12
    faiss.omp_set_num_threads(threads)
    check(faiss.omp_get_max_threads()==threads and faiss.__version__=='1.16.0','Faiss')
    order=np.arange(len(docs),dtype='i8')
    meta=dict(arm=arm,seed=seed,threads=threads,faiss=faiss.__version__,numpy=np.__version__)
    if arm=='P':
        h=train_pq(docs,seed,meta,ref)
    else:
        check(digest(order)==ref['order_sha'],'order')
        h=faiss.IndexHNSWFlat(384,16,faiss.METRIC_INNER_PRODUCT)
        h.hnsw.efConstruction=40
        h.hnsw.rng=faiss.RandomGenerator(seed)
        for i in range(0,len(order),50000):
            h.add(docs[order[i:i+50000]])
        check(digest(faiss.vector_to_array(h.hnsw.levels))==ref['level_sha'],'level assignment')
    meta['index']=serialized(h)
    meta['identical']=meta['index']==ref['sha']
    print(tag,'index matches archive',meta['identical'],flush=True)
    graph=Graph(a.job)
    rows=[];data={}
    for label,five,direct in search(h,arm,order.astype('i4'),docs,q):
        fix,paths=two_hop(five,q,graph,docs,ids[:,0])
        m=metrics(five,direct,paths,ids,gold)
        for pool,ix in POOLS.items():
            rows.append(dict(arm=arm,seed=seed,setting=label,pool=pool,n=len(ids[ix]),
                             **{k:int(v[ix].sum()) for k,v in m.items()}))
        for k,v in [('ids',five),('paths',paths),('direct',direct),('fix',fix)]:data[label+'_'+k]=v
        print(tag,label,'held-out coverage',rows[-1]['complete'],flush=True)
    meta['fields']={k:digest(v) for k,v in data.items()}
    meta['drift']=sorted(k for k in set(meta['fields'])|set(ref['fields']) if meta['fields'].get(k)!=ref['fields'].get(k))
    np.savez_compressed(a.out/(tag+'_eval.npz'),**data)
    with (a.out/(tag+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta['trace']=sha(a.out/(tag+'_eval.npz'))
    put(a.out/(tag+'.json'),meta)
    check(meta['identical'] and not meta['drift'],(tag,'build drift',meta['drift']))
    print('PASS',tag,len(data),'trace arrays',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['queries','vectors','exact','build'])
    for k in ('raw','job','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--vectors',type=Path,help='optional previously encoded fvecs with the published digest')
    p.add_argument('--cuda-python',type=Path)
    p.add_argument('--seed',type=int,choices=[11,23,37])
    p.add_argument('--arm',choices=['A','B','P'],help='P denotes the mixed PQ only')
    p.add_argument('--verify-only',action='store_true',help='stream mixed document vectors without saving')
    p.add_argument('--sample',action='store_true',help='verify 416 CPU and 20000 CUDA rows against the pinned fvecs')
    a=p.parse_args()
    separate(a.out,a.raw,a.job)
    a.out.mkdir(parents=True,exist_ok=True)
    check(a.stage=='build' or (not a.arm and not a.seed),'seed and arm are build options')
    check(a.stage=='vectors' or not (a.verify_only or a.sample),'--verify-only is a vectors option')
    if a.stage=='build':
        if a.arm and a.seed:
            os.environ['OPENBLAS_NUM_THREADS']='6' if a.arm=='P' else '1'
            build(a,a.seed,a.arm)
        else:
            for s in ([a.seed] if a.seed else [11,23,37]):
                for k in ([a.arm] if a.arm else ['A','B','P']):
                    subprocess.run([sys.executable,'-B','-u',__file__,*sys.argv[1:],'--seed',str(s),'--arm',k],check=True)
    else:
        os.environ['OPENBLAS_NUM_THREADS']='6' if a.stage=='exact' else '1'
        {'queries':queries,'vectors':vectors,'exact':exact}[a.stage](a)
if __name__=='__main__':main()
