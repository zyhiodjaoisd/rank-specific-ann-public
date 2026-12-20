"""Rebuild actual contexts. Never send corpus text outside the loopback interface."""
from pathlib import Path
import csv,hashlib,sys,random,json,urllib.request,time,argparse
import numpy as np
R=Path(__file__).resolve().parents[1]
W=R/'work/transfer'
B=R/'checks/boundaries'
MODEL='mistral-nemo:12b-instruct-2407-q4_K_M'
DIGEST='daf6737417121831e572a9c482e92a221ee0c33537f35f1f857c7b4f7191df55'
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def make_prompt(q,docs):
    return 'Question: '+q+'\nUse the following passages to answer the question. Give only the shortest answer, with no explanation. For yes/no questions output yes or no.\n\n'+docs+'\n\nQuestion: '+q+'\nShort answer:'
def post(k,data=None):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req=urllib.request.Request('http://127.0.0.1:11434/api/'+k,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with op.open(req,timeout=420) as h:return json.load(h)
def cases(stage,controlled):
    sys.path.insert(0,str(R/'work/reader/live'))
    from common import corpus,sha
    import duckdb
    assert sha(controlled/'rows.json')=='b901c3e5e8769eb3ae382ca8b19f3fc717756942f1618929ef6aa2fc7742dc57'
    assert sha(stage/'hotpot_train0.parquet')=='76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68'
    ids=json.loads((controlled/'rows.json').read_text())[1558:]
    db=duckdb.connect(config={'threads':2})
    lookup={digest(i):(q,a) for i,q,a in db.execute('select id,question,answer from read_parquet(?)',[str(stage/'hotpot_train0.parquet')]).fetchall()}
    data=list(csv.DictReader((B/'disagreements.csv').open()))
    paths={(s,j):np.load(B/f'width{s}{j}.npz')['k5_s2'][1558:] for s in [11,23,37] for j in 'HP'}
    idx=[(int(z['seed']),int(z['holdout_row'])) for z in data]
    needed={int(k) for s,i in idx for j in 'HP' for k in paths[s,j][i] if k>=0}
    bodies={k:t for k,t in corpus(stage) if k in needed}
    assert len(needed)==len(bodies)
    jobs={};items=[]
    for s,i in idx:
        q,a=lookup[ids[i][1]]
        for j in 'HP':
            keys=[int(k) for k in paths[s,j][i] if k>=0]
            docs='\n\n'.join(bodies[k] for k in keys)
            prompt=make_prompt(q,docs)
            key=digest(prompt)
            jobs[key]=prompt
            items.append(dict(seed=s,i=i,j=j,sha=key,answer=a,keys=keys))
    assert len(jobs)==269 and len(items)==384 and len(set(i for s,i in idx))==125
    return jobs,items
def run(args):
    jobs,items=cases(args.stage,args.controlled)
    W.mkdir(exist_ok=True,parents=True)
    out=W/'nemo.jsonl'
    records={t['sha']:t for t in map(json.loads,out.read_text('utf8').splitlines())} if out.exists() else {}
    assert all(t['digest']==DIGEST and k in jobs for k,t in records.items())
    (W/'lookup.json').write_text(json.dumps(items))
    assert any(m['name']==MODEL and m['digest']==DIGEST for m in post('tags')['models'])
    version=post('version')['version']
    order=[]
    for s in (11,23,37):
        pairs=[x for x in items if x['seed']==s]
        indices=sorted(set(x['i'] for x in pairs),key=lambda i:digest('nemo-'+str(i)))
        for i in indices:
            order+=sorted([x['sha'] for x in pairs if x['i']==i])
        if args.first:break
    order=list(dict.fromkeys(order))
    print(version,len(order),'prompts',len(records),'cached',np.percentile([len(jobs[k].split()) for k in order],[0,50,100]),flush=True)
    start=time.monotonic()
    with out.open('a',encoding='utf-8') as f:
        for a,k in enumerate(order,1):
            if k in records: continue
            if time.monotonic()-start>args.hours*3600:raise TimeoutError('Resume with the same command')
            t0=time.monotonic()
            for ctx in (4096,8192,16384):
                options=dict(num_ctx=ctx,temperature=0,num_predict=32,seed=42,num_thread=args.threads,num_batch=256,num_gpu=args.gpu)
                r=post('chat',dict(model=MODEL,stream=False,messages=[dict(role='user',content=jobs[k])],options=options,keep_alive='2m'))
                if r['prompt_eval_count']<ctx-40:break
            assert r['done'] and 100<r['prompt_eval_count']<ctx-40 and r['model']==MODEL
            t=dict(sha=k,digest=DIGEST,version=version,options=options,tokens=r['prompt_eval_count'],generated=r['eval_count'],reason=r.get('done_reason'),pred=r['message']['content'])
            print(json.dumps(t),file=f,flush=True)
            print(a,len(order),t['tokens'],t['generated'],round(time.monotonic()-t0,2),'s',flush=True)
            if args.limit and a>=args.limit:break
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',type=Path);p.add_argument('controlled',type=Path)
    p.add_argument('--first',action='store_true');p.add_argument('--hours',type=float,default=6)
    p.add_argument('--threads',type=int,default=8);p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--limit',type=int)
    run(p.parse_args())
