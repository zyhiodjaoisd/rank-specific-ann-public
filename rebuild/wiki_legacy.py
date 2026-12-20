"""Historical 2Wiki FP16 arm. Stream GPU vectors into RAM, reproduce ANN and bootstrap."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse, re, io, hashlib, json, csv
from pathlib import Path
import numpy as np, faiss
from shared import HERE, separate, check, verify, read as load_json, put
from mixed import gpu
from path_expand import expand

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['job','out','cuda-python']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--diagnose-only',action='store_true',help='Reuse verified native ranks and regenerate precision and repair checks')
    args=ap.parse_args()
    separate(args.out,args.job)
    p=args.out/'external2'
    pin=load_json(HERE/'extension_pins.json')['external2']
    for name in ('tokens.npy','texts.json','titles.json','cases.json'):verify(p/name,pin[name])
    v=np.vstack(list(gpu(args,'wiki',102000)))
    buf=io.BytesIO()
    np.save(buf,v)
    check(hashlib.sha256(buf.getbuffer()).hexdigest()==pin['vectors.npy'],'FP16 vector mismatch')
    del buf
    print('PASS 102000 historical 2Wiki BGE vectors',flush=True)
    from wiki_diagnostic import diagnose
    if args.diagnose_only:return diagnose(args.out,v)
    read=lambda k:load_json(p/(k+'.json'))
    cases=read('cases')
    texts=read('texts')
    db=v[:100000];qs=v[100000:]
    assert len(qs)==len(cases)
    faiss.omp_set_num_threads(6)
    h=faiss.IndexHNSWFlat(384,16,faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction=40;h.hnsw.efSearch=256
    faiss.omp_set_num_threads(1)
    h.add(db)
    print('hnsw',flush=True)
    faiss.omp_set_num_threads(6)
    ivf=faiss.IndexIVFFlat(faiss.IndexFlatIP(384),384,1024,faiss.METRIC_INNER_PRODUCT)
    ivf.cp.seed=1312;ivf.cp.niter=15;ivf.cp.spherical=True
    train=db[np.sort(np.random.default_rng(13122026).choice(len(db),65536,replace=False))]
    ivf.train(train)
    coarse=faiss.clone_index(ivf.quantizer)
    r=faiss.IndexIVFPQ(coarse,384,1024,48,8,faiss.METRIC_INNER_PRODUCT)
    r.pq.cp.seed=1312;r.pq.cp.niter=15;r.train(train);r.add(db);r.nprobe=24
    assert np.array_equal(ivf.quantizer.reconstruct_n(0,1024),coarse.reconstruct_n(0,1024))
    print('pq',flush=True)
    flat=faiss.IndexFlatIP(384);flat.add(db)
    scores,ids=flat.search(qs,6)
    for i in np.where(scores[:,4]-scores[:,5]<1e-5)[0]:
        z=db.astype(float)@qs[i].astype(float)
        ids[i]=np.argsort(-z,kind='stable')[:6]
    a=h.search(qs,15)[1]
    a5=h.search(qs,5)[1]
    print('prefix differences',np.any(a5!=a[:,:5],axis=1).sum(),sum(set(x)!=set(y) for x,y in zip(a5,a[:,:5])),flush=True)
    b=r.search(qs,100)[1]
    assert (a>=0).all() and (b>=0).all()
    b=np.stack([x[np.argsort(-(db[x]@q))[:15]] for x,q in zip(b,qs)])
    print('native',flush=True)
    trie={}
    for uid,ll in read('titles').items():
        for title in ll:
            node=trie
            for t in re.findall(r'\w+',title.lower()):node=node.setdefault(t,{})
            node.setdefault(None,set()).add(int(uid))
    class Graph(dict):
        def __missing__(self,key):
            words=re.findall(r'\w+',texts[key]);adj=set()
            for j in range(len(words)):
                node=trie
                for k in range(j,len(words)):
                    node=node.get(words[k])
                    if not node:break
                    if None in node:adj.update(node[None])
            adj.discard(key)
            self[key]=np.array(sorted(adj),int)
            return self[key]
    g=Graph()
    ranks={}
    for label,native in [('hnsw256',a),('refine24',b)]:
        ranks[label+'_direct']=native.tolist()
        ranks[label+'_graph']=[list(map(int,expand(row[:5],q,2,g,db)[0][:15])) for row,q in zip(a5 if label=="hnsw256" else native,qs)]

    for name,obj in [('h5',a5.tolist()),('ranks',ranks),('exact',ids[:,:5].tolist())]:
        f=p/(name+'.json')
        f.write_bytes(json.dumps(obj).encode())
        verify(f,pin[f.name])
    db=v[:100000].astype(np.float64);q=v[100000:].astype(np.float64)
    exact=np.array(json.loads((p/'exact.json').read_text()))
    gaps=[];mismatches=[];ties=[]
    for start in range(0,len(q),50):
        sims=q[start:start+50]@db.T
        for i,s in enumerate(sims,start):
            z=np.argpartition(-s,5)[:6]
            a=np.sort(s[z])[::-1]
            gaps.append(a[4]-a[5])
            if a[4]-a[5]<1e-12:ties.append(i)
            if min(s[exact[i]])<a[4]-1e-12:mismatches.append(i)
    print('exact',len(exact),'mismatches',len(mismatches),'boundary ties',len(ties))
    assert not mismatches
    np.save(p/'gaps.npy',np.array(gaps))
    r=read('ranks'); h,d,b,z=r.values()
    cases=read('cases'); e=read('exact'); a=read('h5')
    assert list(r)==['hnsw256_direct','hnsw256_graph','refine24_direct','refine24_graph']
    assert all(len(ll)==len(cases)==2000 for ll in [h,d,b,z,e,a])
    assert all(len(row)==len(set(row)) and 5<=len(row)<=15 for ll in r.values() for row in ll)
    full=np.array([len(x)==len(y)==15 for x,y in zip(d,z,strict=True)])
    same=np.array([set(x)==set(y[:5]) for x,y in zip(a,h)])
    print('prefix order mismatches',sum(x!=y[:5] for x,y in zip(a,h)),'set mismatches',sum(~same))
    print('short lists',sum(len(x)<15 for x in d),sum(len(x)<15 for x in z))
    rec=lambda x: np.array([len(set(u[:5])&set(v))*20 for u,v in zip(x,e,strict=True)])
    hit=lambda x: np.array([100*int(set(c[-1])<=set(v)) for c,v in zip(cases,x,strict=True)])
    rh,rr=rec(a),rec(b)
    hd,hg,rd,rg=map(hit,[h,d,b,z])
    metrics=[('recall',rh,rr),('direct',hd,rd),('expanded',hg,rg),('h_gain',hd,hg),('pq_gain',rd,rg),('interaction',hg-hd,rg-rd)]
    rows=[['set','metric','n','left','right','delta','lo','hi','up','down']]
    for label,mask in [('all',np.ones(len(cases),bool)),('qa',np.arange(len(cases))<200),('matched_prefix',same),('untied',np.load(p/'gaps.npy')>=1e-12),('both_15',full)]:
        rng=np.random.default_rng(1512)
        n=sum(mask)
        effects=np.stack([b[mask]-a[mask] for _,a,b in metrics],axis=1).astype(float)
        boot=np.vstack([rng.multinomial(n,np.full(n,1/n),size=500)@effects/n for _ in range(20)])
        for (k,x,y),v,ci in zip(metrics,effects.T,np.percentile(boot,[2.5,97.5],axis=0).T):
            rows.append([label,k,n,x[mask].mean(),y[mask].mean(),v.mean(),*ci,sum(v>0),sum(v<0)])
    with (p/'summary.csv').open('w',newline='') as f:csv.writer(f).writerows(rows)

    verify(p/'summary.csv',pin['summary.csv'])
    put(p/'verification.json',dict(queries=2000,verified=['vectors.npy','h5.json','ranks.json','exact.json','summary.csv']))
    print('PASS legacy 2Wiki')
    diagnose(args.out,v)

if __name__=='__main__':main()
