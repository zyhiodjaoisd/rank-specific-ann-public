import numpy as np
def expand(x,v,depth,g,docs):
    raw=docs[x]@v
    base=dict(zip(x,raw.tolist()))
    scores=base.copy()
    seeds=x[np.argsort(-raw)[:2]]
    edges=0;done=0
    for step in range(depth):
        if not len(seeds):break
        cost=sum(len(g[u]) for u in seeds)
        new=set()
        for u in seeds:
            a=g[u]
            if not len(a):continue
            sims=docs[a]@v
            w=np.exp((sims.astype(float)-sims.max())/.05)
            w/=w.sum()
            bonus=.5*max(0,base[u])*(.5**step)
            for j,s,b in zip(a,sims,w*bonus):
                if j not in base:
                    base[j]=float(s);new.add(j)
                scores[j]=scores.get(j,base[j])+b
        done+=1;edges+=cost
        if step+1<depth:seeds=sorted(new,key=lambda u:(-base[u],u))[:2]
    return sorted(scores,key=lambda u:(-scores[u],u)),base,edges,done
