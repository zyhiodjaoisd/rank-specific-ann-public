"""Recreate a disjoint calibration pool, FP32 encodings and title graph for 2Wiki."""
from pathlib import Path
import numpy as np,sys,json,hashlib,collections,re
R=Path(__file__).resolve().parents[1]
W=R/'work/transfer/wiki'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def inputs(src,raw=None,prior=None,pins=None):
    import duckdb,tokenizers
    W.mkdir(exist_ok=True)
    hashes=json.loads((R/'work/reader/rebuild/hashes.json').read_text()) if pins is None else {'external2/'+k:v for k,v in pins.items()}
    valid=(raw/'external2' if raw else src)/'validation.parquet'
    for name in ['cases.json','texts.json','titles.json','tokens.npy']:
        assert sha(src/name)==hashes['external2/'+name]
    assert sha(valid)=='408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59'
    if prior is None:assert sha(src/'prior_questions.sha256')=='4b181ec6f0f8781f415db09afb23cc6837c673c56c4fcc49aec4dbf53f633491'
    texts=json.loads((src/'texts.json').read_bytes())
    original=json.loads((src/'cases.json').read_bytes())
    doc={t:i for i,t in enumerate(texts)}
    assert len(doc)==100000
    used=set((src/'prior_questions.sha256').read_text().splitlines()) if prior is None else set(prior)
    digest=lambda s:hashlib.sha256(s.encode()).hexdigest()
    norm=lambda s:' '.join(s.lower().split())
    candidates=[];seen=set()
    db=duckdb.connect(config={'threads':1,'memory_limit':'256MB'})
    q=db.execute('select id,question from read_parquet(?)',[str(valid)]).fetchall()
    order=sorted(q,key=lambda x:digest('ext2-v1-'+x[0]))
    rank={k:i for i,(k,v) in enumerate(order)}
    cur=db.execute('select id,question,supporting_facts,context from read_parquet(?)',[str(valid)])
    while rows:=cur.fetchmany(128):
        for k,query,s,ctx in rows:
            by=collections.defaultdict(set)
            for t,b in zip(ctx['title'],ctx['sentences'],strict=True):by[t].add(norm(' '.join(b)))
            labels=set(s['title'])
            if len(labels)<2 or any(len(by[z])!=1 for z in labels):continue
            ids={doc.get(next(iter(by[z]))) for z in labels}
            if None in ids or len(ids)!=len(labels):continue
            candidates.append((rank[k],k,query,sorted(ids)))
    pool=[]
    for _,k,query,ids in sorted(candidates):
        t=digest(norm(query))
        if t in used:continue
        used.add(t)
        pool.append((k,query,ids))
    assert len(pool)==11990 and pool[:2000]==[(x[1],x[2],x[4]) for x in original]
    seen={i for _,_,a in pool[:2000] for i in a}
    cal=[x for x in pool[2000:] if not seen.intersection(x[2])][:1024]
    assert len(cal)==1024
    allrows=cal+pool[:2000]
    gold=np.full((3024,15),-1,'i4')
    for i,(_,_,g) in enumerate(allrows):gold[i,:len(g)]=g
    np.save(W/'gold.npy',gold)
    np.save(W/'row_hash.npy',np.array([digest(k) for k,q,a in allrows]))
    del doc,order,pool,cal,candidates
    db.close()
    tokenizer=(raw if raw else W.parent/'model')/'tokenizer.json'
    assert sha(tokenizer)=='d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'
    tok=tokenizers.Tokenizer.from_file(str(tokenizer));tok.no_padding()
    def tokens(a,prefix,limit):
        tok.enable_truncation(max_length=limit)
        y=np.zeros((len(a),limit),'uint16')
        for j in range(0,len(a),256):
            for i,z in enumerate(tok.encode_batch([prefix+v for v in a[j:j+256]]),j):
                y[i,:len(z.ids)]=z.ids
        return y
    x=[q for k,q,g in allrows]
    b=tokens(x,'Represent this sentence for searching relevant passages: ',256)
    ref=np.load(src/'tokens.npy',mmap_mode='r')
    assert np.array_equal(ref[100000:],b[1024:])
    np.save(W/'bge_cal.npy',b[:1024])
    z=np.lib.format.open_memmap(W/'tokens.npy','w+',dtype='uint16',shape=(103024,512))
    z[:3024]=tokens(x,'query: ',512)
    for i in range(0,len(texts),4096):
        z[3024+i:3024+i+4096]=tokens(texts[i:i+4096],'passage: ',512)
    z.flush();del z
    print('2Wiki original cases reproduced. Additional nonoverlapping calibration candidates',len(b)-2000,flush=True)
    trie={}
    for uid,ll in json.loads((src/'titles.json').read_bytes()).items():
        for title in ll:
            node=trie
            for t in re.findall(r'\w+',title.lower()):node=node.setdefault(t,{})
            node.setdefault(None,set()).add(int(uid))
    off=[0]
    with (W/'nb.i32').open('wb') as h:
        for key,s in enumerate(texts):
            words=re.findall(r'\w+',s);adj=set()
            for j in range(len(words)):
                node=trie
                for k in range(j,len(words)):
                    node=node.get(words[k])
                    if not node:break
                    if None in node:adj.update(node[None])
            adj.discard(key)
            off.append(off[-1]+len(adj))
            h.write(np.array(sorted(adj),dtype='<i4').tobytes())
    np.save(W/'off.npy',np.array(off))
    print('2Wiki title edges',off[-1])
def bge(control):
    assert sha(control/'encode.py')=='0acc98a7eb54e45d1d09217cb34fdcf55439dd72869e9a81088cfd026e242e09'
    sys.path.insert(0,str(control))
    from encode import embed,torch
    w=control/'wiki'
    assert sha(w/'complete.json')=='eb10315cf94e7f410d8082a796a9513613442b76da254e862a6f95f67725902f'
    v=np.lib.format.open_memmap(W/'bge.npy','w+',dtype='float32',shape=(103024,384))
    with torch.inference_mode():v[:1024]=embed(np.load(W/'bge_cal.npy'))
    for k,h in json.loads((w/'complete.json').read_text()).items():
        assert sha(w/k)==h
        i=int(k.split('.')[0]);x=np.load(w/k)
        j=3024+i if i<100000 else 1024
        v[j:j+len(x)]=x
    assert np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5)
    v.flush()
    print('2Wiki BGE verified')
if __name__=='__main__':{'prepare':inputs,'bge':bge}[sys.argv[1]](Path(sys.argv[2]).resolve())
