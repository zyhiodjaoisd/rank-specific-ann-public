"""Paired test of first-five exact cutoffs. Distinguish collisions from shared token sequences."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
from core import *
check()
src2=root/'ae_v51/work/external/external2'
token=np.load(src2/'tokens.npy',mmap_mode='r')
old=np.load(root/'review_v6/external_exact.npz')
ref=old['top']
assert np.isclose(old['gaps'][:,:5].min(1),0,rtol=0,atol=1e-12).sum()==796
def same(ids):
    rows=token[ids[:,:6]]
    return np.all(rows[:,:5]==rows[:,1:6],axis=2)
baseline=old['gaps'][:,:5]<=1e-12
log('old tied',int(baseline.any(1).sum()),'identical-token',int((baseline&same(ref)).any(1).sum()))
if sys.argv[-1]=='old':sys.exit()
w=p/'wiki'
for f,v in read(w/'complete.json').items():assert sha(w/f)==v
stack=np.vstack([np.load(w/f'{i}.npy') for i in range(0,102000,10000)]).astype(np.float64)
assert stack.shape==(102000,384)
db=stack[:100000];q=stack[100000:]
ids=[];scores=[]
for j in range(0,len(q),128):
    for row in q[j:j+128]@db.T:
        candidates=np.flatnonzero(row>=np.partition(row,-16)[-16])
        ix=candidates[np.lexsort((candidates,-row[candidates]))[:16]]
        ids.append(ix);scores.append(row[ix])
ids=np.asarray(ids);scores=np.asarray(scores)
new=-np.diff(scores[:,:6],axis=1)<=1e-12
a,b=baseline.any(1),new.any(1)
def stat(x,idx):
    tok=same(idx)
    return dict(total=int(x.any(1).sum()),per_rank=x.sum(0).tolist(),same_tokens_any=int((x&tok).any(1).sum()),different_tokens_any=int((x&~tok).any(1).sum()))
s=dict(n=len(q),old=stat(baseline,ref),fp32=stat(new,ids),resolved=int((a&~b).sum()),newly_tied=int((~a&b).sum()),both=int((a&b).sum()),neither=int((~a&~b).sum()))
save(w/'ties.npz',old=baseline,new=new,old_tokens=same(ref),new_tokens=same(ids),ids=ids,scores=scores)
commit(w/'report.json',s);log('PASS',s)

