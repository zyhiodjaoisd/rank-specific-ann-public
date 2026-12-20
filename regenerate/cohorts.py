import json,gzip,hashlib,re
from pathlib import Path
import numpy as np, duckdb
def key(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(s):return ' '.join(s.lower().split())
def bare(s):return re.sub(r'[\W_]+','',s.casefold())
def parsed(raw,passages,pilot):
    mq=[json.loads(x) for x in (raw/'musique.jsonl').read_text(encoding='utf8').splitlines()]
    docs={}
    with gzip.open(passages,'rb') as f:
        for i,line in enumerate(f):
            if i>=368270:break
            s=json.loads(line)[2]
            docs[s]=i
    with duckdb.connect(config={'threads':2}) as db:
        prev=db.execute('SELECT id,question FROM read_parquet(?)',[str(raw/'validation.parquet')]).fetchall()
        old=prev+[(q['id'],q['question']) for q in mq]+pilot
        used={uid for uid,_ in old}
        seen={norm(q) for _,q in old}
        eligible={}
        train={}
        cursor=db.execute('select id,question,type,supporting_facts,context from read_parquet(?) order by id',[str(raw/'hotpot_train0.parquet')])
        while batch:=cursor.fetchmany(256):
            for u,q,k,f,c in batch:
                train[u]=q
                dupe=u in used or norm(q) in seen
                used.add(u)
                seen.add(norm(q))
                if dupe:continue
                gold=set()
                for title,j in zip(f['title'],f['sent_id'],strict=True):
                    if c['title'].count(title)!=1:break
                    s=c['sentences'][c['title'].index(title)]
                    if not (0<=j<len(s) and s[j].strip()):break
                    gold.add(docs[norm(' '.join(s))])
                else:
                    if len(gold)==2:eligible[u]=gold
    # Preserve the early pilot and transfer partitions before selecting the study cohorts.
    reserved=sorted((u for u,g in eligible.items() if max(g)<100000),key=lambda u:key('real-audit-v1'+u))[:2600]
    pool=sorted(eligible.keys()-set(reserved),key=lambda u:key('transfer-v1-'+u))
    hot=pool[4000:6000]
    # The MuSiQue pilot used a permutation of file positions with PCG64 seed 42.
    exclude=set(np.random.default_rng(42).permutation(len(mq))[:1000])
    ms=set(norm(mq[i]['question']) for i in exclude)|{norm(train[u]) for u in hot}
    music={}
    for i,r in enumerate(mq):
        v=norm(r['question'])
        if i in exclude or v in ms:continue
        ms.add(v)
        target=[norm(a['paragraph_text']) for a in r['paragraphs'] if a['is_supporting']]
        if len(set(target))==len(target) and all(s in docs for s in target):music[r['id']]={docs[t] for t in target}
    # Split by digest, then emit questions in the original group order.
    a,b=[],[]
    for source,group,ncal in [('hotpot',hot,232),('musique',list(music),126)]:
        audit=sorted(group,key=lambda u:key('hop-v1-'+u))[len(group)//2:]
        chosen=sorted(audit,key=lambda u:key('gen-v1-'+u))[250:]
        ranks=sorted(chosen,key=lambda u:key('hold-v1-'+u))
        cal,test=set(ranks[:ncal]),set(ranks[ncal:])
        a.extend([source,key(u)] for u in group if u in cal)
        b.extend([source,key(u)] for u in group if u in test)
    prior=reserved+pool[:6000]
    banned=set().union(*[eligible[u] for u in prior],*music.values())
    seen={bare(q) for _,q in prev}|{bare(r['question']) for r in mq}|{bare(train[u]) for u in prior}
    fresh=[]
    for u in sorted(pool[6000:],key=lambda u:key('fresh400-v1-'+u)):
        v=bare(train[u])
        if v in seen or eligible[u]&banned:continue
        fresh.append(u)
        seen.add(v)
        if len(fresh)==400:break
    order=a+b+[['fresh',key(u)] for u in fresh]
    # Both downstream passes add all validation records themselves. The historic
    # Hotpot pilot is a subset of validation, so only IRCoT needs explicit intake.
    support=set().union(*(eligible[u] for u in prior+fresh))
    earlier=set(prior)|{u for u,_ in pilot if u in train}
    exclusions=dict(
        intake=[sorted({key(u) for u,_ in pilot}), sorted({key(norm(q)) for _,q in pilot})],
        earlier_train_ids=sorted({key(u) for u in earlier}-{u for _,u in order}),
        earlier_question_overlap=[],
        other_supports=sorted(key("doc/"+str(i)) for i in banned-support))
    if (len(eligible),len(music),len(a),len(b),len(fresh),len(earlier),len(banned))!=(45201,1316,358,800,400,8612,16545):
        raise ValueError("Unexpected cohort sizes")
    return order,exclusions

def serialize(data):
    return (json.dumps(data,indent=1,allow_nan=False)+"\n").encode()

def derive(raw,job,pilot):
    examples=[]
    for part in pilot.decode("utf8").split("# METADATA: ")[1:]:
        examples.append((json.loads(part.splitlines()[0])['qid'],part.split('\nQ: ',1)[1].split('\nA: ',1)[0]))
    if len(examples)!=29:
        raise ValueError("Unexpected pilot size")
    a,b=parsed(raw,job/'passages.jsonl.gz',examples)
    return {'development.json':serialize(a),'exclusions.json':serialize(b)}

