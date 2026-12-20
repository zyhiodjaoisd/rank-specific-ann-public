"""Position decomposition of the preselected contrasts. Positive counts favor HNSW."""
from pathlib import Path
import numpy as np,csv
p=Path(__file__).resolve().parent
out=p/'seed11'
g=np.load(p/'gold.npy');i=np.arange(len(g))
split={'cal':i<358,'original':(i>=358)&(i<1158),'additional':(i>=1158)&(i<1558),'holdout':i>=1558}
def load(file):return dict(np.load(out/file))
with (p/'results/pairs.csv').open() as f:rows=list(csv.DictReader(f))
res=[]
for arm in sorted({r['arm'] for r in rows}):
    vec='mixed' if arm=='A' else 'fp32'
    gt=load(vec+'_exact.npz')['ids'][:,:5]
    gold=(gt[:,:,None]==g[:,None,:]).any(2)
    h=load(arm+'_eval.npz');v=load(vec+'_pq_eval.npz')
    for r in rows:
        pool=r['pool']
        if r['arm']!=arm or pool not in split:continue
        q=split[pool]
        a,b=[(gt[:,:,None]==x[:,None,:]).any(2) for x in (h[r['H']+'_ids'],v[r['P']+'_ids'])]
        delta=a.astype(int)-b
        assert (delta[q,0]*gold[q,0]).sum()==int(r['first_gap'])
        assert abs(delta[q].sum()-round((float(r['H_R5'])-float(r['P_R5']))*q.sum()/20))==0
        for j in range(5):
            mask=q&gold[:,j]
            net=int(delta[q,j].sum());ann=int(delta[mask,j].sum())
            res.append(dict(arm=arm,basis=r['basis'],pool=pool,H=r['H'],P=r['P'],rank=j+1,annotated=int(mask.sum()),H_only=int((a[q,j]&~b[q,j]).sum()),P_only=int((b[q,j]&~a[q,j]).sum()),net=net,annotated_net=ann,unannotated_net=net-ann))
with (p/'results/positions.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
print('PASS',len(res),'rank comparisons')
