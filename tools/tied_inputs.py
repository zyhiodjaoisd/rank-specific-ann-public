"""Retokenize the *same* BGE-tied pairs without truncation. No new ANN query."""
import numpy as np,json,sys,hashlib
from pathlib import Path
from transfer_common import *
def run(src,vocab=None):
    import tokenizers
    from prepare_transfer import sha
    assert sha(src/'texts.json')=='ec17f74b3bf902e2c85a7860c9ab704de00b9152c27716debfadb883de92d735'
    vocab=vocab or W/'model/tokenizer.json'
    assert sha(vocab)=='d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'
    tok=tokenizers.Tokenizer.from_file(str(vocab));tok.no_padding();tok.no_truncation()
    text=json.loads((src/'texts.json').read_bytes())
    w=W/'wiki'
    z=np.load(w/'bge_exact.npz')
    x=z['ids'][358:]
    i,r=np.where(-np.diff(z['scores'][358:],axis=1)<=1e-12)
    old=np.load(src/'tokens.npy',mmap_mode='r')
    new=np.load(w/'tokens.npy',mmap_mode='r')[3024:]
    pairs=[];ts={}
    def digest(a):
        return hashlib.sha256(np.asarray(a,dtype='<u2').tobytes()).hexdigest()
    for d in np.unique(x[i]):
        ts[d]=tok.encode(text[d]).ids
        assert ts[d][0]==101 and ts[d][-1]==102
        assert (ts[d][:255]+[102] if len(ts[d])>=256 else ts[d])==old[d,:min(256,len(ts[d]))].tolist()
    for a,b in zip(i,r):
        left,right=x[a,b:b+2]
        assert left!=right and text[left]!=text[right] and np.array_equal(old[left],old[right])
        row=dict(i=a,r=b+1,x=left,y=right)
        for name,k in [('x',left),('y',right)]:
            seq=ts[k]
            normalized=tok.normalizer.normalize_str(text[k])
            pieces=[p for p,_ in tok.pre_tokenizer.pre_tokenize_str(normalized)]
            row[name+'_norm']=hashlib.sha256(normalized.encode()).hexdigest()
            row[name+'_pieces']=hashlib.sha256(json.dumps(pieces).encode()).hexdigest()
            row[name+'_n']=len(seq)
            row[name+'_256']=digest(old[k])
            row[name+'_512']=digest(seq[:511]+[102] if len(seq)>512 else seq)
            row[name+'_all']=digest(seq)
            row[name+'_e5']=digest(new[k])
        pairs.append(row)
    table(w/'collisions.csv',pairs)
def replay(source,out):
    root=source/'wiki'
    z=np.load(root/'bge_exact.npz')
    v=np.load(root/'e5_exact.npz')
    x=z['ids'][358:]
    i,r=np.where(-np.diff(z['scores'][358:],axis=1)<=1e-12)
    tied=np.any(-np.diff(v['scores'][358:],axis=1)<=1e-12,axis=1)
    with (root/'collisions.csv').open() as f:pairs=list(csv.DictReader(f))
    assert len(pairs)==len(i) and len(set(i))==796
    for a,b,t in zip(i,r,pairs):
        assert [int(t[k]) for k in ['i','r','x','y']]==[a,b+1,*x[a,b:b+2]]
        assert t['x_256']==t['y_256']
        if t['x_all']==t['y_all']:
            assert t['x_512']==t['y_512'] and t['x_norm']!=t['y_norm'] and t['x_pieces']==t['y_pieces']
    outrows=[]
    for key in ['256','512','all','e5','norm','pieces']:
        eq=np.array([v['x_'+key]==v['y_'+key] for v in pairs])
        same=np.unique(i[eq])
        outrows.append(dict(tokenizer_input=key,total_pairs=len(i),identical_pairs=eq.sum(),n_questions=len(set(i)),still_colliding=len(same),all_separated=len(set(i))-len(same),still_colliding_but_new_ranks_strict=(~tied[same]).sum()))
    table(out/'collisions.csv',outrows)
if __name__=='__main__':
    run(Path(sys.argv[1]))
    (W/'summary').mkdir(exist_ok=True)
    replay(W,W/'summary')
