"""Join full, unaltered prompt digests to the measured 1M path IDs and rescore each answer."""
from transfer_common import *
from actual_reader import DIGEST,digest
import string,re,json,collections
B=R/'checks/boundaries'
def norm(s):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def stats(candidate,ref):
    x,y=norm(candidate),norm(ref)
    a,b=x.split(),y.split()
    n=len(a);m=len(b)
    h=sum((collections.Counter(a)&collections.Counter(b)).values())
    em=int(x==y)
    veto=int(not em and bool({x,y}&{'yes','no','noanswer'}))
    return dict(npred=n,ngold=m,overlap=h,veto=veto,em=100*em,f1=100. if em else 0. if veto else 200*h/(n+m))
def records(out):
    meta=json.loads((W/'lookup.json').read_text())
    raw=[t for t in map(json.loads,(W/'nemo.jsonl').read_text('utf8').splitlines())]
    jobs={t['sha']:t for t in raw}
    assert len(raw)==len(jobs)
    items=[x for x in meta if x['seed']==11]
    assert set(jobs)>={x['sha'] for x in items} and len(items)==116
    rows=[]
    for x in items:
        t=jobs[x['sha']]
        assert t['digest']==DIGEST and t['options']['seed']==42 and t['options']['temperature']==0 and t['options']['num_predict']==32
        assert t['tokens']<t['options']['num_ctx']-40 and t['tokens']>100
        rows.append(dict(i=x['i'],side=x['j'],ids=digest(json.dumps(x['keys'])),prompt=x['sha'],answer=digest(x['answer']),response=digest(t['pred']),
                version=t['version'],tokens=t['tokens'],generated=t['generated'],reason=t['reason'],ctx=t['options']['num_ctx'],**stats(t['pred'],x['answer'])))
    table(out/'reader_rows.csv',rows)
def score(folder,out,ids=None,full=None):
    with (folder/'reader_rows.csv').open() as h:rows=list(csv.DictReader(h))
    scores={};qs={};seen=set()
    if ids is None:
        ids={a:np.load(B/f'width11{a}.npz')['k5_s2'][1558:] for a in 'HP'}
        with (B/'disagreements.csv').open() as h:
            full={int(x['holdout_row']):('H' if x['H']=='1' else 'P') for x in csv.DictReader(h) if int(x['seed'])==11}
    assert len(full)==58 and len(rows)==116 and len(set(x['prompt'] for x in rows))==116
    for r in rows:
        i=int(r['i']);side=r['side']
        assert r['ids']==digest(json.dumps([int(k) for k in ids[side][i] if k>=0]))
        assert qs.setdefault(i,r['answer'])==r['answer'] and (i,side) not in seen
        seen.add((i,side))
        assert 100<int(r['tokens'])<int(r['ctx'])-40 and 0<int(r['generated'])<=32
        a,b,h,em,veto=(int(r[k]) for k in ('npred','ngold','overlap','em','veto'))
        assert h<=min(a,b) and em in (0,100) and veto in (0,1)
        assert not em or a==b==h
        f=100. if em else 0. if veto else 200*h/(a+b)
        assert abs(f-float(r['f1']))<1e-9
        scores[i,side]=[f,em]
    agg=[]
    for subset in ('all','H','P'):
        idx=[i for i in sorted(full) if subset=='all' or full[i]==subset]
        mats={a:np.array([scores[i,a] for i in idx]) for a in 'HP'}
        for j,metric in enumerate(('F1','EM')):
            h,p=(mats[a][:,j] for a in 'HP')
            d=h-p;lo,hi=interval(d)
            agg.append(dict(complete=subset,metric=metric,n=len(idx),H=h.mean(),P=p.mean(),gap=d.mean(),lo=lo,hi=hi,H_better=(d>0).sum(),P_better=(d<0).sum(),same=(d==0).sum()))
    table(out/'reader.csv',agg)
    print('PASS 58 pairs, truncated by length',sum(r['reason']=='length' for r in rows),'tokens',min(int(r['tokens']) for r in rows),max(int(r['tokens']) for r in rows))
if __name__=='__main__':
    out=W/'summary';out.mkdir(exist_ok=True,parents=True)
    records(out);score(out,out)
