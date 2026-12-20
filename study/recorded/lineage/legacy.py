"""Replay retrieval, repair and candidate generation from scored native starts."""
import hashlib,json
from pathlib import Path
import numpy as np

H=['H256','H512','H1024','H2048']
P=['P24x100','P48x100','P24x200','P48x200','P64x200','P128x400']
ORDER=H+P+['Exact','Merge']
MODELS=['bge','mini']
MODES=['original','refine','11','23','37','53','71']
def need(ok, detail):
    if not ok: raise ValueError(detail)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):
    x=np.asarray(a,dtype='<i8')
    return hashlib.sha256(str(x.shape).encode()+x.tobytes()).hexdigest()
def pack(rows):
    a=np.full((len(rows),15),-1,dtype=np.int32)
    for i,r in enumerate(rows):a[i,:len(r)]=r
    return a
def expand(starts, ip, adj):
    x=np.asarray(starts,dtype=np.int64)
    need(len(set(x))==5 and min(x)>=0,'bad starts')
    raw=ip(x)
    base=dict(zip(x,raw.tolist()))
    scores=base.copy()
    todo=x[np.argsort(-raw)[:2]]
    for depth in range(2):
        new=set()
        for u in todo:
            ids=adj(u)
            if not len(ids): continue
            sims=ip(ids)
            weights=np.exp((sims.astype(float)-sims.max())/.05)
            weights/=weights.sum()
            amount=.5*max(0,base[u])*(.5**depth)
            for j,s,b in zip(ids,sims,weights*amount):
                if j not in base:
                    base[j]=float(s)
                    new.add(j)
                scores[j]=scores.get(j,base[j])+b
        todo=sorted(new,key=lambda k:(-base[k],k))[:2]
    return sorted(scores,key=lambda k:(-scores[k],k))[:15]
def repaired(x,gt,mode,ip,wiki):
    force=[gt[:1],gt[1:],gt][mode-1]
    if wiki and set(force)<=set(x):return x
    keep=[int(j) for j in gt if j in force or j in x]
    rest=np.array([int(j) for j in x if j not in gt],dtype='i8')
    if len(rest):rest=rest[np.argsort(-ip(rest))]
    return np.array(keep+rest[:5-len(keep)].tolist(),dtype='i8')
def compute(data,tape,label):
    out={}
    def run(name,starts,mask=None):
        rows=[]
        for i,x in enumerate(starts):
            if mask is not None and not mask[i]:
                rows.append([])
            else:
                rows.append(expand(x,tape.at(i),tape.graph))
        out[name]=pack(rows)
    if label in MODELS:
        for mode in MODES:run(label+mode,data[mode])
        return out
    gt=data['exact']
    if label=='main':
        for k in H:out[k+'_ids']=data[k]
        for k in P:
            picks=[row[np.argsort(-v)[:5]] for row,v in zip(data[k],data[k+'_score'],strict=True)]
            out[k+'_ids']=np.stack(picks)
        out['Exact_ids']=gt
        mixed=[]
        for i,(a,b) in enumerate(zip(data['H256'],out['P24x100_ids'],strict=True)):
            x=np.union1d(a,b)
            mixed.append(x[np.lexsort((x,-tape.at(i)(x)))[:5]])
        out['Merge_ids']=np.stack(mixed)
        for k in ORDER:run(k+'_graph',out[k+'_ids'])
        pairs=['H256','P24x100']
        active=np.ones(len(gt),dtype=bool)
    else:
        pairs=['H','P']
        active=(data['gaps']>1e-12).all(1)
        out['mask']=active
        for k in pairs:run(k+'0',data[k])
    for k in pairs:
        rows=out[k+'_ids'] if label=='main' else data[k]
        for step in (1,2,3):
            new=rows.copy()
            for i in np.flatnonzero(active):
                if label=='main' and data['gaps'][i,1]<=1e-12:
                    need(set(rows[i])==set(gt[i]),'tie')
                    continue
                new[i]=repaired(rows[i],gt[i],step,tape.at(i),label=='wiki')
            key=k+str(step)
            if label=='main':out[key+'_ids']=new
            run(key,new,active)
    return out

class Scores:
    """Use the same ordered dot products for a given query and input list."""
    def __init__(self,d):
        self.g={int(j):d['adj'][a:b] for j,a,b in zip(d['node'],d['offset'][:-1],d['offset'][1:],strict=True)}
        self.values={}
        for i,a,b in zip(d['row'],d['ptr'][:-1],d['ptr'][1:],strict=True):
            self.values[(int(i),d['doc'][a:b].tobytes())]=d['ip'][a:b]
        need(len(self.values)==len(d['row']) and len(self.g)==len(d['node']),'duplicate score or node')
        self.used=set()
    def graph(self,u):return self.g[int(u)]
    def at(self,i):
        def read(ids):
            key=int(i),np.asarray(ids,dtype='<i4').tobytes()
            self.used.add(key)
            return self.values[key]
        return read
