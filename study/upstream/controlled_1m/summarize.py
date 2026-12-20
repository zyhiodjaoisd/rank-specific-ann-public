"""Aggregate frozen traces without the model or indexes. Supports incomplete runs."""
from pathlib import Path
import numpy as np,csv,json,sys
p=Path(__file__).resolve().parent
out=p/'seed11'
target=Path(sys.argv[1]) if len(sys.argv)>1 else p/'results'
target.mkdir(exist_ok=True)
def load(f):return json.loads(f.read_text(encoding='utf8'))
def write(name,rows):
    assert rows
    f=target/(name+'.csv')
    tmp=f.with_suffix('.stage')
    with tmp.open('w',newline='',encoding='utf8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(f)
def count(a):return int(np.count_nonzero(a))
def hit(a,b):return (a[:,:,None]==b[:,None,:]).any(1)
cfg=load(p/'config.json')
gold=np.load(p/'gold.npy')
def full(a):return (hit(a,gold)|(gold<0)).all(1)
n=len(gold);q=np.arange(n)
assert n==3558
domains=np.array([r[0] for r in load(p/'rows.json')])
pools={'cal':q<358,'original':(q>=358)&(q<1158),'additional':(q>=1158)&(q<1558),'holdout':q>=1558}
assert [count(z) for z in pools.values()]==cfg['splits']
for d in ('hotpot','musique'):pools['original_'+d]=pools['original']&(domains==d)
assert count(pools['original_hotpot'])==518 and count(pools['original_musique'])==282
allrows=[];pairs=[];diag=[];res=[];matches=[];cost=[];mechanism=[];ties=[];chain=[]
seen=set();prior={}
for key,(kind,rand,m,efc) in cfg['conditions'].items():
    if not all((out/f'{t}.npz').exists() for t in (key+'_graph',key+'_eval',kind+'_pq_eval')):continue
    meta=load(out/(key+'.json'))
    cost.append(dict(arm=key,kind=kind,shuffled=int(rand),M=m,efC=efc,elapsed=round(meta['build_s'],3),peak_MB=round(meta['peak_build_rss_bytes']/1e6,1),size_MB=round(meta['bytes']/1e6,1),sha=meta['sha']))
    x=dict(np.load(out/(key+'_eval.npz')));x.update(np.load(out/(kind+'_pq_eval.npz')))
    graph=dict(np.load(out/(key+'_graph.npz')))
    t=np.load(out/(kind+'_exact.npz'));gt=t['ids'][:,:5]
    assert np.array_equal(gt[:,0],graph['rank1'])
    score=t['scores'];gaps=-np.diff(score,axis=1)
    tied=gaps[:,:5].min(1)<=cfg['eps'];label=hit(gold,gt)
    pools2={**pools,**{k+'_strict':s&~tied for k,s in pools.items()}}
    if kind not in seen:
        for pool,ix in pools.items():
            ties.append(dict(embedding=kind,pool=pool,n=count(ix),tie1=count(gaps[ix,0]<=cfg['eps']),tie5=count(gaps[ix,4]<=cfg['eps']),tie15=count(gaps[ix,14]<=cfg['eps']),any1to5=count(ix&tied)))
    by={};stats={}
    for name in [f'H{h}' for h in cfg['h_ef']]+[f'P{a}x{b}' for a,b in cfg['pq_menu']]:
        a=x[name+'_ids'];path=x[name+'_paths']
        assert a.shape==(3558,5) and path.shape==(2,n,15)
        hit5=hit(a,gt);first=hit5[:,0];firstgold=first&label[:,0]
        assert np.array_equal(path[0,first],path[1,first])
        assert (x[name+'_fix']==gt[:,0,None]).any(1).all()
        old=full(path[0]);fix=full(path[1]);direct=full(x[name+'_direct'])
        by[name]=(hit5,firstgold,old,fix)
        for pool,ix in pools2.items():
            z=dict(arm=key if name.startswith('H') else kind,pool=pool,setting=name,n=count(ix),ties=count(ix&tied),
               correct5=count(hit5[ix]),r5=round(hit5[ix].mean()*100,6),r1_in5=count(ix&first),eligible1=count(ix&label[:,0]),
               gold1=count(ix&firstgold),gold5=count(hit5[ix]&label[ix]),direct15=count(ix&direct),complete=count(ix&old),restored=count(ix&fix),
               restore_gain=count(ix&fix&~old),restore_loss=count(ix&old&~fix),prefix_diff=count(ix&(x[name+'_direct'][:,:5]!=a).any(1)))
            assert z['complete']+z['restore_gain']-z['restore_loss']==z['restored']
            stats[pool,name]=z
            if name.startswith('H') or kind not in seen:allrows.append(z)
    # rank only on calibration hits. Denominator is 5*358 for both indexes.
    ranked=[]
    for h in cfg['h_ef']:
        for a,b in cfg['pq_menu']:
            ch,cp=[stats['cal',i]['correct5'] for i in [f'H{h}',f'P{a}x{b}']]
            if min(ch,cp)*100>=90*1790 and max(ch,cp)*100<=93*1790 and abs(ch-cp)*100<=1790:
                ranked.append((abs(ch-cp),abs((ch+cp)*100-183*1790),h,a,b))
    best=min(ranked)[2:] if ranked else None
    matches.append(dict(arm=key,candidates=len(ranked),chosen=' '.join(map(str,best)) if best else 'NA',H_cal_R5=' '.join(str(round(stats['cal',f'H{h}']['r5'],4)) for h in cfg['h_ef']),P_cal_R5=' '.join(str(round(stats['cal',f'P{a}x{b}']['r5'],4)) for a,b in cfg['pq_menu'])))
    for basis,opt in [('fixed',cfg['fixed_pair']),('matched',best)]:
        if opt is None:continue
        h,a,b=opt;hs=f'H{h}';ps=f'P{a}x{b}'
        hu,hg,hy,hf=by[hs];pu,pg,py,pf=by[ps]
        for pool,ix in pools2.items():
            u,v=stats[pool,hs],stats[pool,ps]
            row=dict(arm=key,basis=basis,pool=pool,n=u['n'],H=hs,P=ps,H_R5=u['r5'],P_R5=v['r5'],eligible1=u['eligible1'],H_first=u['gold1'],P_first=v['gold1'],first_gap=u['gold1']-v['gold1'],H_full=u['complete'],P_full=v['complete'],Honly=count(ix&hy&~py),Ponly=count(ix&py&~hy),full_gap=u['complete']-v['complete'],H_fix=u['restored'],P_fix=v['restored'],fix_gap=u['restored']-v['restored'])
            assert row['Honly']-row['Ponly']==row['full_gap']
            pairs.append(row)
            if pool=='holdout' and basis=='fixed':res.append(row)
            if not pool.endswith('_strict'):
                for group,mk in [('P_only',pg&~hg),('H_only',hg&~pg),('both',pg&hg),('neither',label[:,0]&~pg&~hg)]:
                    s=ix&mk
                    if not s.any():continue
                    d=dict(arm=key,basis=basis,pool=pool,group=group,n=count(s),unreachable=count(s&(graph['from_entry']<0)),recovered2048=count(s&by['H2048'][1]))
                    for item in ['indegree','outdegree','level','from_entry','to_entry','margin12','margin15','ip']:
                        vals=graph[item][s]
                        if 'entry' in item:vals=vals[vals>=0]
                        d[item]=round(float(np.median(vals)),7) if len(vals) else ''
                    mechanism.append(d)
    hu,hg,hy,hf=by['H256'];pu,pg,py,pf=by['P24x100']
    if prior:
        for pool,s in pools.items():
            d=dict(before=prior['key'],after=key,pool=pool,n=count(s))
            for label0,a0,b0 in zip(['H_first','P_first','H_full','P_full'],prior['fields'],[hg,pg,hy,py]):
                d[label0+'_gain']=count(s&~a0&b0);d[label0+'_loss']=count(s&a0&~b0)
            chain.append(d)
    prior=dict(key=key,fields=[hg,pg,hy,py])
    for j in range(n):
        diag.append(dict(arm=key,query_row=j,pool=next(k for k,s in pools.items() if s[j]),doc_id=gt[j,0],gold_first=int(label[j,0]),H_first=int(hu[j,0]),P_first=int(pu[j,0]),H_full=int(hy[j]),P_full=int(py[j]),H_fix=int(hf[j]),P_fix=int(pf[j]),entry_id=int(graph['entry_id']),**{k:graph[k][j] for k in ['position','level','indegree','outdegree','from_entry','to_entry','ip','margin12','margin15']}))
    seen.add(kind)
for name,rows in [('operating_points',allrows),('pairs',pairs),('rank1_nodes',diag),('mechanism',mechanism),('holdout',res),('matches',matches),('build_cost',cost),('ties',ties),('adjacent',chain)]:
    if rows:write(name,rows)
print('PASS summary',len(cost),'builds',len(diag),'query records',flush=True)

