import numpy as np
def decide(h,p,sh,sp):
    # ranks have been recomputed by the same inner product as the path code
    a,b=h[:2];c,d=p[:2]
    if a==d and b!=c:return 1
    if b==c and a!=d:return 0
    return -1
def best(sh,sp):
    return int(sp[0]>sh[0])
def merge(h,p,docs,v):
    ids=np.union1d(h,p)
    return ids[np.lexsort((ids,-(docs[ids]@v)))[:5]]

