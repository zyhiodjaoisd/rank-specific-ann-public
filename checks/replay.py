"""Reproduce the new comparisons from the numerical supplement. Run with Python and NumPy."""
from pathlib import Path
import hashlib,itertools
import numpy as np
if not __debug__:raise RuntimeError('Run with assertions enabled')
d=Path(__file__).resolve().parent
for line in (d/'SHA256SUMS').read_text().splitlines():
 h,name=line.split('  ',1)
 assert Path(name).name==name and name not in ('','.','..')
 assert hashlib.sha256((d/name).read_bytes()).hexdigest()==h
q=dict(np.load(d/'quality.npz',allow_pickle=False))
diff=[];full=[];deficits=[]
for seed in [11,23,37]:
 prefix=f'cal_{seed}_'
 c={k[len(prefix):]:int(a.sum()) for k,a in q.items() if k.startswith(prefix)}
 assert len(c)==15
 pairs=[]
 n=358*5
 for ef,(pr,cap) in itertools.product((16,24,32,48,64,96,128,256,512,1024,2048),[(24,100),(48,100),(64,200),(128,400)]):
  a,b=c[f'H{ef}'],c[f'P{pr}x{cap}']
  if min(a,b)*1000>=965*n and max(a,b)*1000<=985*n and abs(a-b)*100<=n:
   pairs.append((abs(a-b),abs(1000*(a+b)-1950*n),ef,pr,cap))
 assert min(pairs)[2:]==(256,128,400)
 h,p=[q[f'eval_{seed}_{k}'].astype(float) for k in ('H256','P128x400')]
 assert h.shape==p.shape==(2000,7)
 full.append([h[:,0].mean(),p[:,0].mean()])
 diff.append(h-p)
 deficits.append(int((h[:,0]-p[:,0]).sum()))
 print('Build',seed,'H256 versus P128x400, full counts',int(h[:,0].sum()),int(p[:,0].sum()))
assert deficits==[-31,-25,-34]
a=np.array(diff)
assert a[:,:,2:].sum((0,1)).tolist()==[-92,2,39,27,59]
print('Net hits by rank',a[:,:,2:].sum((0,1)))
print('Mean coverage (%)',np.round(100*np.mean(full,0),2))
x=np.stack([a[:,:,2:].sum(-1)/5,a[:,:,0],a[:,:,1]],-1).mean(0)
rng=np.random.Generator(np.random.PCG64(171237))
boot=np.concatenate([x[rng.integers(0,2000,(100,2000))].mean(1) for _ in range(100)])
ci=100*np.column_stack((x.mean(0),np.percentile(boot,[2.5,97.5],axis=0,method='linear').T))
print('Graph minus refined (pp), mean and paired 95% interval')
print('Recall@5 / coverage / coverage after restoring first neighbors')
print(np.round(ci,3))
np.testing.assert_allclose(ci,[[.117,-.150,.390],[-1.5,-2.117,-.9],[-.517,-.917,-.133]],atol=.00051)
s=dict(np.load(d/'service.npz',allow_pickle=False))
eq=[v for k,v in s.items() if k.startswith('equal_')]
assert len(eq)==80 and sum(a.size for a in eq)==188640 and all((a==1).all() for a in eq)
print('Ordered output checks on Ryzen',sum(a.size for a in eq))
def metric(host,k,w):
 a=np.stack([s[f'{host}_{k}_{w}_{i}'] for i in range(5)])
 assert a.shape==(5,2358,2)
 a=a[:,358:]
 p=np.percentile(a[:,:,1]-a[:,:,0],95,axis=1,method='linear')/1e6
 t=2e12/(a[:,:,1].max(1)-a[:,:,0].min(1))
 return float(np.median(p)),float(np.median(t)),min(p),max(p)
expected=[[-1.514,-1.221,.071,3.041],[.261,.503,.908,1.766],[-3.506,-3.369,-2.625,-.968],[-.350,-.213,.002,.434]]
for (g,p),j in zip([('E256','P48x200'),('E128','P64x200')],[0,2]):
 print(g,p,'full counts',*[int(s['full_'+k].sum()) for k in (g,p)])
 for i,h in enumerate(('Hygon','Ryzen')):
  delta=[]
  for w in [1,2,4,8]:
   a,b=metric(h,g,w),metric(h,p,w)
   delta.append(round(a[0]-b[0],3))
   print(h,w,'P95 (ms)',round(a[0],3),round(b[0],3),'QPS',round(a[1]),round(b[1]))
   if j==2 and i==1 and w==4:assert max(a[2],b[2])<=min(a[3],b[3])
   if j==2 and w==8:assert (round(a[1]),round(b[1]))==[(1911,1415),(5537,6548)][i]
  print('Table 5',g,h,delta)
  assert delta==expected[i+j]
assert [int(s['full_'+k].sum()) for k in ('E128','P64x200')]==[1410,1460]
print('PASS')
