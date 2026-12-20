"""Prepare identical local rows for the two-encoder sensitivity check."""
from pathlib import Path
import numpy as np,hashlib,json,sys
R=Path(__file__).resolve().parents[1]
W=R/'work/transfer'
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def prepare(s,c,bodies=None):
    import tokenizers,duckdb
    if bodies is None:
        sys.path.insert(0,str(R/'work/reader/live'))
        from common import corpus
        bodies=corpus(s)
    graph=c/'rq3/data' if (c/'rq3/data').is_dir() else c
    for p,h in {
        c/'rows.json':'b901c3e5e8769eb3ae382ca8b19f3fc717756942f1618929ef6aa2fc7742dc57',
        c/'gold.npy':'0c791c53dcda995609a8fa9ea7623eeb47bb49aa7c37a5f409ad1e52f23699fe',
        graph/'offsets.npy':'39786b32c097e65496a786b3b9508b171da211e4542fcf7416decafa1fc1ce17',
        graph/'neighbors.i32':'543199d54336c8cb92421d0adde059f26cbd312b769ae27d2fff2a303dab15cc',
        c/'fp32_q.npy':'e45a16eb2d53e63f07334e5adea4c976ad3439f1d2d4f4700582553a3e9aabb9',
        c/'fp32.npy':'eee006d27f9f9277215ef65f3143046354f08d166021c676f21817bb39cf7cd1',
        s/'hotpot_train0.parquet':'76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68',
        s/'musique.jsonl':'15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b',
        s/'tokenizer.json':'d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'}.items():assert sha(p)==h,p
    rows=json.loads((c/'rows.json').read_text())
    mus=np.flatnonzero([i in range(358,1158) and a[0]=='musique' for i,a in enumerate(rows)])
    assert len(mus)==282
    g=np.load(c/'gold.npy')
    off=np.load(graph/'offsets.npy');nb=np.memmap(graph/'neighbors.i32','<i4','r')
    support=np.unique(g[g>=0])
    def adj(i):return nb[off[i]:off[i+1]]
    core=np.union1d(support,np.concatenate([adj(i) for i in support]))
    rest=np.random.default_rng(190579).choice(np.setdiff1d(np.arange(1000000),core),65536-len(core),replace=False)
    ids=np.union1d(core,rest).astype('i4');assert len(ids)==65536
    rev=np.full(1000001,-1,'i4');rev[ids]=np.arange(len(ids))
    gold=rev[g];assert np.array_equal(gold<0,g<0)
    edges=[];offsets=[0]
    for i in ids:
        a=rev[adj(i)];a=a[a>=0]
        edges.append(a);offsets.append(offsets[-1]+len(a))
    print('supports/core/all/edges',len(support),len(core),len(ids),offsets[-1],flush=True)
    np.savez(W/'slice.npz',ids=ids,gold=gold,mu=mus,core=len(core),off=offsets,nb=np.concatenate(edges))
    np.save(W/'bge.npy',np.vstack((np.load(c/'fp32_q.npy'),np.load(c/'fp32.npy',mmap_mode='r')[ids])))
    db=duckdb.connect(config={'threads':2})
    key=lambda s:hashlib.sha256(s.encode()).hexdigest()
    look={key(i):v for i,v in db.execute('select id,question from read_parquet(?)',[str(s/'hotpot_train0.parquet')]).fetchall()}
    with (s/'musique.jsonl').open(encoding='utf8') as h:
        for x in map(json.loads,h):look[key(x['id'])]=x['question']
    texts=['query: '+look[u] for d,u,n in rows]
    texts+=['passage: '+v for i,v in bodies if rev[i]>=0]
    assert len(texts)==69094
    tok=tokenizers.Tokenizer.from_file(str(s/'tokenizer.json'));tok.no_padding()
    tok.enable_truncation(max_length=512)
    tokens=np.zeros((len(texts),512),'uint16');length=[]
    for j in range(0,len(texts),512):
        for i,x in enumerate(tok.encode_batch(texts[j:j+512]),j):
            tokens[i,:len(x.ids)]=x.ids
            length.append(len(x.ids)+sum(max(0,len(o.ids)-2) for o in x.overflowing))
    assert (tokens[:,0]==101).all() and (tokens.max()<30522)
    np.save(W/'tokens.npy',tokens);np.save(W/'length.npy',np.array(length))
    print('lengths',np.percentile(length,[0,50,90,99,100]),'over256/512',sum(k>256 for k in length),sum(k>512 for k in length))
if __name__=='__main__':prepare(Path(sys.argv[1]),Path(sys.argv[2]))
