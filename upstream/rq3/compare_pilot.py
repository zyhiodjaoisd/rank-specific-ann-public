"""Local-only paired sanity check. No retuning or new claims about the cause of changes."""
import sys, csv, json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
def summarize(a):
    test=a[358:];sp=(test[:,3]-test[:,1])/1e6
    return 2e12/(int(test[:,3].max())-int(test[:,1].min())),float(np.percentile(sp,95))
out=Path(sys.argv[1]) if len(sys.argv)>1 else p/'shared'
orig=p/'pilot'
stats=[]
for f in sorted(out.glob('*/*.npy'),key=lambda f:f.relative_to(out).parts):
    if not f.with_suffix('.json').exists():continue
    b=orig/f.relative_to(out)
    x=np.load(f);y=np.load(b)
    r=json.loads(f.with_suffix('.json').read_text())
    assert x.shape==y.shape==(2358,25)
    assert np.array_equal(x[:,0],y[:,0]),f
    top=int(np.any(x[:,5:10]!=y[:,5:10],axis=1).sum());tail=int(np.any(x[:,10:]!=y[:,10:],axis=1).sum())
    q,p95=summarize(x);old,base=summarize(y)
    a=dict(seed=r['seed'],setting=r['setting'],workers=r['workers'],mode=r['mode'],rep=r['rep'],top5_diff=top,final15_diff=tail,thread_qps=old,fork_qps=q,ratio=q/old,old_p95_ms=base,new_p95_ms=p95,pss_mib=r['pss_kib']/1024,delta_private_mib=r['private_growth_kib']/1024)
    stats.append(a)
    if a['setting'] in ['E64','P24x100','E256','P128x400'] and r['seed']==11 and a['workers'] in (1,16):
        print(r['setting'],a['workers'],a['rep'],'QPS',round(old),round(q),'x',round(q/old,2),'PSS',round(a['pss_mib'],1),'delta',round(a['delta_private_mib'],1),'ID changes',top,tail)
print('checked',len(stats),'top5 changes',sum(a['top5_diff'] for a in stats),'path changes',sum(a['final15_diff'] for a in stats))
if (out/'complete.json').exists():
    assert len(stats)==208 and not any(r['top5_diff'] or r['final15_diff'] for r in stats)
    with (out/'thread_fork.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)

