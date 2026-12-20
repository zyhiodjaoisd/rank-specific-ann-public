"""Regenerate the 1,204 strict FP16 questions and first-rank interventions."""
import numpy as np
from shared import HERE, check, verify, read, put
from path_expand import expand
from indexes import digest
from exact import top16

def padded(rows):
    a=np.full((len(rows),15),-1,'i8')
    for i,r in enumerate(rows):a[i,:len(r)]=r
    return a

def diagnose(root,v):
    pin=read(HERE/'extension_pins.json')
    p=root/'external2'
    for name in ['h5.json','ranks.json','cases.json','tokens.npy']:verify(p/name,pin['external2'][name])
    for name in ['off.npy','nb.i32','bge_exact.npz']:
        verify(root/'wiki'/name,pin['wiki'][name] if name!='bge_exact.npz' else pin['exact']['wiki/'+name])
    off=np.load(root/'wiki/off.npy')
    nb=np.memmap(root/'wiki/nb.i32','<i4','r')
    class Graph:
        def __getitem__(self,i):return nb[off[i]:off[i+1]].astype('i8')
    g=Graph()
    db,q=v[:100000],v[100000:]
    accurate=db.astype('f8')
    rows=[];scores=[]
    for start in range(0,len(q),128):
        for row in q[start:start+128].astype('f8')@accurate.T:
            ids=top16(row)[:6]
            rows.append(ids)
            scores.append(row[ids])
    ids=np.stack(rows)
    tied=-np.diff(np.stack(scores),axis=1)<=1e-12
    mask=~tied.any(1)
    pairs=np.load(p/'tokens.npy',mmap_mode='r')[ids]
    check(np.all((pairs[:,1:]==pairs[:,:5]).all(2)[tied]),'distinct token tie')
    with np.load(root/'wiki/bge_exact.npz') as z:
        current=(-np.diff(z['scores'][358:],axis=1)<=1e-12).any(1)
    counts=[int(s.sum()) for s in (~mask,current,~mask&~current,mask&current)]
    check(counts==[796,796,9,9],('precision tie transitions',counts))
    paths=read(p/'ranks.json')
    gold=padded([t[-1] for t in read(p/'cases.json')])
    ans=dict(mask=mask,gold=gold,exact=ids[:,:5])
    coverage={}
    for label,native,original in [('H',read(p/'h5.json'),paths['hnsw256_graph']),
              ('P',np.asarray(paths['refine24_direct'])[:,:5],paths['refine24_graph'])]:
        ans[label+'raw']=np.array(native,'i8')
        ans[label+'0']=padded(original)
        totals=[]
        for step in range(4):
            result=np.full((len(q),15),-1,'i4')
            for i in np.flatnonzero(mask):
                r=ans[label+'raw'][i]
                target=ids[i,:5]
                must=(target[:0],target[:1],target[1:],target)[step]
                chosen=r
                if not set(must)<=set(r):
                    keep=[k for k in target if k in must or k in r]
                    rest=np.array([k for k in r if k not in target],int)
                    rest=rest[np.argsort(-(db[rest]@q[i]))]
                    chosen=np.array(keep+list(rest[:5-len(keep)]))
                check(len(set(chosen))==5 and set(must)<=set(chosen),'repair')
                reranked=expand(chosen,q[i],2,g,db)[0][:15]
                result[i,:len(reranked)]=reranked
            if step==0:check(np.array_equal(result[mask],ans[label+'0'][mask]),'native paths')
            else:ans[label+str(step)]=result
            complete=((gold<0)|(result[:,:,None]==gold[:,None,:]).any(1)).all(1)
            totals.append(int(complete[mask].sum()))
        coverage[label]=totals
    check(np.array_equal(ans['H3'],ans['P3']),'full repair')
    drift=[k for k,h in pin['diagnostic'].items() if digest(ans[k])!=h]
    check(not drift,('2Wiki diagnostic drift',drift))
    np.savez_compressed(p/'diagnostic.npz',**ans)
    put(p/'diagnostic.json',dict(strict=int(mask.sum()),ties=counts,order=['native','first','rest','all'],
        complete=coverage,verified_arrays=len(ans)))
    print('PASS 2Wiki strict',mask.sum(),coverage,flush=True)
