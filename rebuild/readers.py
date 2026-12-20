"""Reconstruct prompts from the public sources, generate locally or rescore by digest."""
import argparse, itertools, json, random, sys
from pathlib import Path
import duckdb, numpy as np
from shared import HERE, separate, PINS, check, verify, sha, read, put
from transfer_inputs import corpus, key, PIN
from transfer_common import complete, table
from actual_reader import post, make_prompt, MODEL, DIGEST
from score_actual import stats, score

MODELS={'nemo':(MODEL,DIGEST),
        'qwen':('qwen3-vl:2b-instruct-q4_K_M','afc393e3572c07db0bc84aa460d928a16c75f3fbb9ca9e0dccc4fbd2dafb573e'),
        'gemma':('gemma3:4b','68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7')}
MASKS=('00','10','01','11')

def source(raw,job,subset):
    for name in ['gold.npy','rows.json']:verify(job/name,PINS['inputs'][name])
    rows=read(job/'rows.json')[subset]
    gold=np.load(job/'gold.npy')[subset]
    wanted={u:d for d,u,_ in rows}
    data={}
    verify(raw/'hotpot_train0.parquet',PINS['sources']['hotpot_train0.parquet']['sha256'])
    with duckdb.connect(config={'threads':1}) as db:
        for uid,q,a in db.execute('select id,question,answer from read_parquet(?)',[str(raw/'hotpot_train0.parquet')]).fetchall():
            if key(uid) in wanted:data[key(uid)]=(uid,q,[a])
    if 'musique' in wanted.values():
        verify(raw/'musique.jsonl',PINS['sources']['musique.jsonl']['sha256'])
        with (raw/'musique.jsonl').open(encoding='utf8') as f:
            for t in map(json.loads,f):
                u=key(t['id'])
                if u in wanted:data[u]=(t['id'],t['question'],[t['answer']]+t['answer_aliases'])
    check(data.keys()==wanted.keys(),'question mapping')
    return [(d,*data[u]) for d,u,_ in rows],gold

def nemo(raw,job):
    rows,gold=source(raw,job,slice(1558,None))
    paths={}
    for side,arm,label in [('H','E','H256'),('P','P','P128x400')]:
        path=job/f'11_{arm}_eval.npz'
        verify(path,PIN['nemo'][arm])
        with np.load(path) as z:paths[side]=z[label+'_paths'][0,1558:]
    h,p=(complete(paths[s],gold) for s in 'HP')
    full={int(i):'H' if h[i] else 'P' for i in np.where(h!=p)[0]}
    check(len(full)==58 and list(full.values()).count('H')==16,'seed 11 discordance')
    needed={v for i in full for s in 'HP' for v in paths[s][i] if v>=0}
    body={i:t for i,t in corpus(job) if i in needed}
    for i in sorted(full,key=lambda i:key('nemo-'+str(i))):
        d,u,q,answers=rows[i]
        for side in 'HP':
            yield i,side,u,answers,[int(k) for k in paths[side][i] if k>=0],q,body,full,paths

def interventions(raw,job):
    rows,gold=source(raw,job,slice(358,1158))
    # Only the historical candidate pool and the prior exclusions are experimental inputs.
    x=read(HERE/'t09_candidates.json')
    check(len(x)==len(rows)==800 and sum(r[2] for r in x)==42,'candidate roster')
    eligible=[]
    for i,((d,u,q,a),(base,pool,excluded)) in enumerate(zip(rows,x,strict=True)):
        g=set(map(int,gold[i]))-{-1}
        if not excluded and len(base)==15 and len(g)==2 and g<=set(base) and len(pool)>=2:
            eligible.append((i,d,u,base,pool,sorted(g,key=base.index)))
    check(len(eligible)==331,'T09 eligibility')
    chosen=[]
    for d,n in [('hotpot',187),('musique',13)]:
        chosen+=sorted((t for t in eligible if t[1]==d),key=lambda t:key('rep200:'+t[2]))[:n]
    needed={k for _,_,_,base,pool,_ in chosen for k in base+pool}
    body={i:t for i,t in corpus(job) if i in needed}
    size={k:len(t.split()) for k,t in body.items()}
    for i,d,u,base,pool,(s,t) in sorted(chosen,key=lambda t:t[2]):
        j,k=min(itertools.permutations(pool,2),key=lambda z:abs(size[z[0]]-size[s])+abs(size[z[1]]-size[t]))
        for mask in MASKS:
            edits={s:[j,s][int(mask[0])],t:[k,t][int(mask[1])]}
            ids=[edits.get(k,k) for k in base]
            check(len(set(ids))==15 and len({s,t}&set(ids))==mask.count('1'),'invalid intervention')
            yield i,mask,u,rows[i][3],ids,rows[i][2],body,d,None

def prepare(raw,job,study):
    prompts={}; meta=[]
    for i,arm,u,answers,ids,q,body,group,paths in (nemo if study=='nemo' else interventions)(raw,job):
        text=make_prompt(q,'\n\n'.join(body[k] for k in ids))
        h=key(text)
        prompts[h]=(u,text)
        meta.append((h,i,arm,answers,ids,group))
    check(len(prompts)==len(meta)==(116 if study=='nemo' else 800),'prompt multiplicity')
    digest=key(''.join(sorted(prompts)))
    check(digest==PIN['prompt_sets'][study],('prompt set',digest))
    print('PASS',study,len(prompts),'unique prompts',digest,flush=True)
    return prompts,meta,paths

def logs(path,tag,prompts,partial=False):
    rows={}
    if path.exists():
        with path.open(encoding='utf8') as f:
            for r in map(json.loads,f):
                h=r['sha']
                check(h in prompts and h not in rows,'duplicate or foreign prompt')
                if tag=='nemo':
                    check(r['digest']==DIGEST and (r['options']['temperature'],r['options']['num_predict'],r['options']['seed'])==(0,32,42),'inference options')
                    check(100<r['tokens']<r['options']['num_ctx']-40 and 0<r['generated']<=32,'token count')
                else:
                    check(r['u']==prompts[h][0] and 100<r['prompt_eval_count']<12250,'record mismatch')
                    if 'digest' in r:check(r['digest']==MODELS[tag][1],'model digest')
                rows[h]=r
    if not partial:check(rows.keys()==prompts.keys(),'missing responses')
    return rows

def generate(out,tag,prompts):
    model,digest=MODELS[tag]
    check(any(t['name']==model and t['digest']==digest for t in post('tags')['models']),'local model digest')
    version=post('version')['version']
    path=out/(tag+'.jsonl')
    seen=logs(path,tag,prompts,True)
    check(all(r.get('digest')==digest and r.get('version')==version for r in seen.values()),'cannot mix runs')
    order=list(prompts)
    if tag=='nemo':
        order=[h for j in range(0,len(order),2) for h in sorted(order[j:j+2])]
    else:
        order.sort()
        random.Random(1412).shuffle(order)
    with path.open('a',encoding='utf8') as f:
        for j,h in enumerate(order,1):
            if h in seen:continue
            u,prompt=prompts[h]
            for ctx in ((4096,8192,16384) if tag=='nemo' else (5120,12288)):
                options=dict(num_ctx=ctx,num_batch=256,temperature=0,seed=42,num_predict=32)
                if tag=='nemo':options.update(num_thread=8,num_gpu=0)
                if tag=='gemma':options['num_gpu']=24
                r=post('chat',dict(model=model,stream=False,messages=[dict(role='user',content=prompt)],options=options,**({'keep_alive':'2m'} if tag=='nemo' else {})))
                if r['prompt_eval_count']<ctx-40:break
            n=r['prompt_eval_count']
            check(r['done'] and r['model']==model and 100<n<ctx-40,'context overflow or wrong model')
            record=dict(u=u,sha=h,digest=digest,version=version,options=options,tokens=n,prompt_eval_count=n,
                        generated=r['eval_count'],reason=r.get('done_reason'),pred=r['message']['content'])
            print(json.dumps(record),file=f,flush=True)
            print(tag,j,len(order),flush=True)

def rescore(tag,records,meta,paths,out):
    vals=[];domains=[]
    for h,i,arm,refs,ids,group in meta:
        r=records[h]

        if tag=='nemo':
            vals.append(dict(i=i,side=arm,ids=key(json.dumps(ids)),prompt=h,answer=key(refs[0]),response=key(r['pred']),
                        version=r['version'],tokens=r['tokens'],generated=r['generated'],reason=r['reason'],ctx=r['options']['num_ctx'],**stats(r['pred'],refs[0])))
        else:
            vals.append(max(stats(r['pred'],a)['f1'] for a in refs))
            if arm=='00':domains.append(group)
    if tag=='nemo':
        table(out/'reader_rows.csv',vals)
        score(out,out,paths,group)
        return (out/'reader.csv').read_bytes()==(HERE.parent/'checks/transfer/reader.csv').read_bytes()
    d=np.array(domains)
    a,b,c,e=np.array(vals).reshape(200,4).T
    rng=np.random.default_rng(1412)
    ix=np.hstack([rng.choice(z,(10000,len(z))) for z in [np.where(d==x)[0] for x in np.unique(d)]])
    results=[];match=True
    for k,v in [('second',e-(b+c)/2),('interaction',e-b-c+a)]:
        lo,hi=np.percentile(v[ix].mean(1),[2.5,97.5])
        results.append(dict(model=tag,contrast=k,n=len(d),F1=v.mean(),lo=lo,hi=hi))
        match &= list(np.round([v.mean(),lo,hi],2))==PIN['T09'][tag][k]
    table(out/(tag+'.csv'),results)
    return match

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['raw','job','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--study',choices=['nemo','t09'],required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--generate',action='store_true')
    mode.add_argument('--logs',type=Path)
    a=p.parse_args()
    separate(a.out,a.raw,a.job)
    if a.logs:separate(a.out,a.logs)
    prompts,meta,paths=prepare(a.raw,a.job,a.study)
    out=a.out/a.study
    out.mkdir(parents=True,exist_ok=True)
    report=dict(study=a.study,prompts=len(prompts),prompt_set=key(''.join(sorted(prompts))),mode='prepare',matches={})
    if a.generate or a.logs:
        report['mode']='local inference' if a.generate else 'rescore'
        for tag in (['nemo'] if a.study=='nemo' else ['qwen','gemma']):
            if a.generate:generate(out,tag,prompts)
            path=(a.logs or out)/(tag+'.jsonl')
            if a.logs:verify(path,PIN['responses'][tag])
            records=logs(path,tag,prompts)
            report['matches'][tag]=bool(rescore(tag,records,meta,paths,out))
            print(tag,len(records),'matches paper',report['matches'][tag])
    put(out/'reader.json',report)
    if a.logs:check(all(report['matches'].values()),'reader mismatch')
if __name__=='__main__':main()
