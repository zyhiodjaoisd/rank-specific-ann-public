"""Audit paired endpoint counts without releasing question records."""
import argparse, csv, hashlib, io, math, statistics, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
BASE=Path(__file__).resolve().parent
MEASURES=('recall5','gold1','full','restored')
SEEDS=(11,23,37)

def need(ok,detail):
    if not ok:raise ValueError(detail)

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def scale(metric):
    return 20 if metric=='recall5' else 100

def same(x,y):
    need(abs(float(x)-float(y))<5.1e-7,(x,y))

def counts(source):
    """Only the authorized check uses ordered records. Each array has H and P arms."""
    keys={(int(r['seed']),r['arm'],r['basis']):r for r in rows(source/'checks/pairs.csv') if r['pool']=='holdout'}
    return keys

def collapse(matrix,source):
    pairs=counts(source)
    need(set(matrix)=={f'{s}_{a}_{b}' for s,a,b in pairs},'65 paired comparisons')
    values=defaultdict(dict)
    for (s,a,b),row in pairs.items():
        v=matrix[f'{s}_{a}_{b}'].astype(np.int64)
        need(v.shape==(2,2000,4) and np.all((v>=0)&(v<=[5,1,1,1])),(s,a,b))
        h,p=v
        for side,vec in [('H',h),('P',p)]:
            sums=vec.sum(0)
            same(sums[0]/100,row[side+'_R5'])
            need(list(sums[1:])==[int(row[side+'_'+m]) for m in ('first','full','fix')],(s,a,b,side))
            for col,prefix in [(1,'first_'),(2,''),(3,'fix_')]:
                field=prefix+side+('only' if prefix else '_only')
                need(int(row[field])==int(np.sum((h[:,col]-p[:,col])==(1 if side=='H' else -1))),field)
        values[a,b][s]=h-p
    for x,y in zip('ABCD','BCDE'):
        for s in SEEDS:
            need(all(pairs[s,u,'fixed']['H']=='H256' for u in (x,y)),'fixed depth')
            values[x+'_to_'+y,'H256'][s]=(matrix[f'{s}_{y}_fixed'][0].astype(np.int64)
                                             -matrix[f'{s}_{x}_fixed'][0])
    return values

def distribution(vectors):
    out=[]
    for (a,b),data in sorted(vectors.items()):
        for j,m in enumerate(MEASURES):
            groups={str(s):v[:,j] for s,v in data.items()}
            if len(data)==3:
                # Sum over matched builds for each question BEFORE any aggregation.
                groups['paired_sum']=sum(groups.values())
            for g,x in sorted(groups.items()):
                hist=Counter(map(int,x))
                limit=(5 if j==0 else 1)*(3 if g=='paired_sum' else 1)
                for d in range(-limit,limit+1):
                    out.append((a,b,m,g,d,hist.get(d,0)))
    return out

def replay(values,ref):
    keys=[k for k,v in values.items() if len(v)==3]
    mat=np.hstack([sum(values[k].values()) for k in keys]).astype(np.float64)
    rng=np.random.default_rng(171237)
    draws=[]
    for _ in range(100):
        indexes=rng.integers(0,2000,size=(100,2000))
        weights=np.stack([np.bincount(row,minlength=2000) for row in indexes])
        draws.append(weights@mat/6000)
    bounds=np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
    for i,(a,b) in enumerate(keys):
        for j,m in enumerate(MEASURES):
            target=ref[a,b,m]
            for t,col in enumerate(['question_lo','question_hi']):
                same(bounds[t,4*i+j]*scale(m),target[col])
    print('PASS ordered replay of',4*len(keys),'intervals with 10000 shared question resamples')

def marginal(hist,measure):
    """Sum 2,000 iid draws from the paired empirical distribution, by FFT."""
    low=min(hist)
    freq=np.array([hist.get(i,0) for i in range(low,max(hist)+1)],float)
    n=int(sum(freq))
    length=n*(len(freq)-1)+1
    size=1<<(length-1).bit_length()
    p=np.fft.irfft(np.fft.rfft(freq/n,n=size)**n,n=size)[:length]
    need(abs(p.sum()-1)<1.e-9 and p.min()>-1.e-11,'convolution mass')
    p=np.maximum(p,0)
    q=np.searchsorted(np.cumsum(p)/p.sum(),[.025,.975])
    return (low*n+q)*scale(measure)/(3*n)

def check(source,private=None):
    ref={(r['arm'],r['basis'],r['metric']):r for r in rows(source/'checks/intervals_pp.csv')}
    need(len(ref)==128,'contrast grid')
    records=rows(BASE/'counts.csv')
    observed=[(r['arm'],r['basis'],r['metric'],r['group'],int(r['effect']),int(r['frequency'])) for r in records]
    if private:
        with np.load(private,allow_pickle=False) as f:
            values=collapse({n:f[n] for n in f.files},source)
        need(observed==distribution(values),'histograms disagree with ordered outcomes')
        replay(values,ref)
    groups=defaultdict(dict)
    for a,b,m,g,d,c in observed:
        k=(a,b,m)
        need(k in ref and g in ('11','23','37','paired_sum') and c>=0 and d not in groups[k,g],'histogram key')
        groups[k,g][d]=c
    diffs=[]
    def mean(k,g):
        h=groups.pop((k,g))
        limit=(5 if k[2]=='recall5' else 1)*(3 if g=='paired_sum' else 1)
        need(set(h)==set(range(-limit,limit+1)) and sum(h.values())==2000,'bins')
        return sum(x*f for x,f in h.items())/2000*scale(k[2])
    for k,r in ref.items():
        a,b,m=k
        estimates=[]
        for s in SEEDS:
            v=r['s'+str(s)]
            if v=='NA':continue
            x=mean(k,str(s))
            same(x,v)
            estimates.append(x)
        need(len(estimates)==int(r['available']),k)
        if estimates:same(statistics.mean(estimates),r['mean_available'])
        if len(estimates)<3:
            need(all(r[f]=='NA' for f in ('seed_t_lo','seed_t_hi','question_lo','question_hi')),k)
            continue
        mu=statistics.mean(estimates)
        spread=4.302652729696142*statistics.stdev(estimates)/math.sqrt(3)
        same(mu-spread,r['seed_t_lo'])
        same(mu+spread,r['seed_t_hi'])
        hist=groups[k,'paired_sum']
        same(mu,mean(k,'paired_sum')/3)
        lo,hi=marginal(hist,m)
        diffs.append(max(abs(lo-float(r['question_lo'])),abs(hi-float(r['question_hi']))))
        if (a,b,m)==('E','high','full'):
            print(f'Coverage H - P {mu:.4f} pp, original [{r["question_lo"]}, {r["question_hi"]}], marginal [{lo:.6f}, {hi:.6f}]')
    need(not groups and len(diffs)==84,'complete comparisons')
    print(f'PASS {len(ref)} rows including missing builds, {len(diffs)} three-build intervals. Largest endpoint difference {max(diffs):.6f} pp.')

def budgets(root):
    entries=rows(root/'checks/boundaries/performance.csv')
    grid={(r['workers'],r['setting']):int(r['full']) for r in rows(root/'checks/scnet8/summary/operating_points.csv')
          if r['mode']=='serial' and r['seed']=='11'}
    cache={}
    for r in entries:
        w=r['workers']
        win,loss=int(r['wins']),int(r['losses'])
        both=grid[w,r['choice']]-win
        zero=2000-win-loss-both
        need(min(win,loss,both,zero)>=0 and both+loss==grid[w,r['vs_R5']] and int(r['gain'])==win-loss,'paired totals')
        key=(loss,win)
        if key not in cache:
            c=np.array([loss,zero+both,win])
            v=np.array([-1,0,1])[c>0]
            draws=np.random.default_rng(190579).multinomial(2000,c[c>0]/2000,size=10000)
            cache[key]=[round(float(x),4) for x in np.percentile((draws@v)*100/2000,[2.5,97.5])]
        for x,y in zip(cache[key],('lo_pp','hi_pp')):same(x,r[y])
    need(len(entries)==1160,'budget rows')
    print('PASS 1160 paired budget intervals from published win, loss and tie counts')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--ordered',type=Path,help='Optional restricted comparison file, for authorized use only')
    args=p.parse_args()
    check(args.source,args.ordered)
    budgets(args.source)
