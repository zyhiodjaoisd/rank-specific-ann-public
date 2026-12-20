"""Answer evidence with token numbering local to a single completion."""
import re, string, hashlib,json,itertools
from collections import Counter
from pathlib import Path
from legacy import *
MASK=['00','10','01','11']
def key(s):return hashlib.sha256(s.encode()).hexdigest()
def encode(pred,refs):
    # No global vocabulary or response hashes in the numerical export.
    codes={'yes':1,'no':2,'noanswer':3}
    def words(s):
        joined=''.join(c for c in s.lower() if c not in string.punctuation)
        words=[]
        for word in joined.split():
            for w in re.split(r'(\b(?:a|an|the)\b)',word):
                if not w:continue
                if w in ('a','an','the'):words.append(0)
                else:words.append(codes.setdefault(w,len(codes)+1))
        return words
    return [words(s) for s in [pred,*refs]]
def features(item):
    need(len(item)>1 and all(type(k)==int and k>=0 for seq in item for k in seq),'token witness')
    x,*refs=[[k for k in z if k] for z in item]
    values=[]
    for y in refs:
        exact=x==y
        veto=(not exact and (x in ([1],[2],[3]) or y in ([1],[2],[3])))
        overlap=sum((Counter(x)&Counter(y)).values())
        f=100. if exact else 0. if veto else 200*overlap/(len(x)+len(y))
        values.append((f,[len(x),len(y),overlap,int(veto),100*int(exact)]))
    best=max(range(len(values)),key=lambda i:values[i][0])
    score,fields=values[best]
    return fields,score,best,max(r[1][-1] for r in values)
def pool(ranks,i):
    base=[int(j) for j in ranks['bgerefine'][i] if j>=0]
    other=sorted({int(k) for rows in ranks.values() for k in rows[i] if k>=0}-set(base))
    return base,other
def make_cases(ranks,gold,meta):
    eligible=[]
    for i in range(800):
        base,other=pool(ranks,i)
        g=set(int(k) for k in gold[i] if k>=0)
        if not meta['excluded'][i] and len(base)==15 and len(g)==2 and g<=set(base) and len(other)>=2:
            eligible.append(i)
    need(len(eligible)==331,'eligibility')
    chosen=[]
    for group,size in [(0,187),(1,13)]:
        keep=[i for i in eligible if meta['domain'][i]==group]
        chosen+=sorted(keep,key=lambda i:meta['priority'][i])[:size]
    chosen.sort(key=lambda i:meta['position'][i])
    lengths=dict(zip(meta['doc'],meta['length'],strict=True))
    outcomes=[]
    for i in chosen:
        base,other=pool(ranks,i)
        a,b=sorted([int(k) for k in gold[i] if k>=0],key=base.index)
        j,k=min(itertools.permutations(other,2),key=lambda p:abs(lengths[p[0]]-lengths[a])+abs(lengths[p[1]]-lengths[b]))
        for m in MASK:
            mapping={a:j if m[0]=='0' else a,b:k if m[1]=='0' else b}
            row=[mapping.get(v,v) for v in base]
            need(len(set(row))==15 and len({a,b}&set(row))==m.count('1'),'T09 arm')
            outcomes.append(row)
    return eligible,chosen,np.array(outcomes,'<i4')
def full(a,g):return ((a[:,:,None]==g[:,None,:]).any(1)|(g<0)).all(1)
def score_all(witness,meta,chosen):
    result={}
    for tag,shape in [('nemo',(58,2,5)),('qwen',(200,4,5)),('gemma',(200,4,5))]:
        result[tag]=np.array([features(x)[0] for x in witness[tag]],'<i4').reshape(shape)
    result['domain']=meta['domain'][chosen].astype('u1')
    h=full(meta['H'],meta['N_gold']);p=full(meta['P'],meta['N_gold'])
    need((h!=p).sum()==58 and (h&~p).sum()==16,'discordant holdout')
    result['covers_h']=h[h!=p].astype('u1')
    return result
