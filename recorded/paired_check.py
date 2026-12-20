"""Verify the main contrast from a rebuilt job. No historical labels are read."""
import sys, hashlib, json
from pathlib import Path
import numpy as np

def require(x, msg):
    if not x:
        raise ValueError(msg)

def measure(job):
    sl = slice(1558,3558)
    with np.load(job/'fp32_exact.npz', allow_pickle=False) as z:
        exact = z['ids'][sl,:5]
        tied = (np.abs(np.diff(z['scores'][sl,:6],axis=1))<=1e-12).any(axis=1)
    g = np.load(job/'gold.npy',allow_pickle=False)
    require(g.shape == (3558,15) and (g[sl,:2]>=0).all() and (g[sl,2:]==-1).all(), 'gold shape')
    gold = g[sl,:2]
    require(len(np.unique(gold))==4000 and not np.isin(gold,g[:1558]).any(),'support overlap')
    ann = (exact[:,:,None]==gold[:,None,:]).any(axis=2)
    obs, net, counts, lost = [], [], [], 0
    for seed in (11,23,37):
        sides = []
        for arm,setting in [('E','H256'),('P','P128x400')]:
            with np.load(job/f'{seed}_{arm}_eval.npz',allow_pickle=False) as z:
                ids, fix = [z[setting+'_'+k][sl] for k in ['ids','fix']]
                paths = z[setting+'_paths'][:,sl]
            hit = (exact[:,:,None]==ids[:,None,:]).any(axis=2)
            restored = (exact[:,:,None]==fix[:,None,:]).any(axis=2)
            require(restored[:,0].all() and np.array_equal(ids[hit[:,0]],fix[hit[:,0]]),'repair')
            lost += int((hit & ~restored).sum())
            covered = (gold[None,:,:,None]==paths[:,:,None,:]).any(axis=-1).all(axis=-1)
            counts.append([seed,arm,int(hit.sum()),int((hit[:,0]&ann[:,0]).sum()),*covered.sum(1).tolist()])
            sides.append((hit.astype(int),covered.astype(int)))
        rank = sides[0][0]-sides[1][0]
        changes = (sides[0][1]-sides[1][1]).T
        net.append(rank.sum(0))
        require((changes[tied].sum(0)==0).all(),'tied pairs affect totals')
        obs.append(np.column_stack((rank.sum(1), changes)))
    a = np.stack(obs)
    # Question is the sampling unit. Keep all three builds of each sampled row together.
    X = a.sum(axis=0)
    rng = np.random.default_rng(171237)
    draws = np.vstack([X[rng.integers(0,2000,size=(100,2000))].sum(axis=1) for _ in range(100)])
    ci = np.percentile(draws, [2.5,97.5],axis=0)/[300,60,60]
    return dict(counts=counts, ties=int(tied.sum()), displaced_exact_hits=lost,
                annotated=ann.sum(0).tolist(), delta_rank=np.sum(net,axis=0).tolist(),
                differences=a.sum(1).tolist(), intervals_pp=ci.round(6).tolist())

if __name__=='__main__':
    if len(sys.argv)!=2: sys.exit('Supply a completed three-seed job directory')
    result=measure(Path(sys.argv[1]))
    print(json.dumps(result,indent=1))
    expected=json.loads(Path(__file__).with_name('paired.json').read_bytes())
    require(result==expected,'rebuilt comparison differs from reference')
    print('PASS three paired builds, 2000 questions, joint question resampling')