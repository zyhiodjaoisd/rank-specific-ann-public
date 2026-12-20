"""Independent transfer inputs. The prior question set is derived, never imported."""
from pathlib import Path
import collections, gzip, hashlib, json, sys
from shared import check, read, verify, put, PINS, norm, HERE
from queries import collect, key

TOOLS=HERE.parent/'tools'
sys.path.insert(0,str(TOOLS))
PIN=read(HERE/'extension_pins.json')
def questions(raw, job):
    for n in ('hotpot_train0.parquet','musique.jsonl','tokenizer.json'):
        verify(raw/n,PINS['sources'][n]['sha256'])
    verify(job/'splits.json',PINS['splits'])
    order=read(job/'splits.json')
    return order,collect(raw,order)

def corpus(job):
    h=hashlib.sha256()
    with gzip.open(job/'passages.jsonl.gz','rb') as f:
        for i,line in enumerate(f):
            h.update(line)
            row=json.loads(line)
            check(i==row[0],i)
            yield i,row[2]
    check(i==999999 and h.hexdigest()==PINS['logical_sha'],'passage order or digest')

def prior(order,q):
    banned={key(norm(q[u][0])) for _,u in order[358:1558]}
    check(len(banned)==1200,'prior questions')
    return banned

def wiki(raw,job,work,order,q):
    import duckdb,numpy as np
    from tokenizers import Tokenizer
    import prepare_wiki_transfer as prep
    src=work/'external2'
    src.mkdir(exist_ok=True)
    old={key(norm(t)) for i,t in corpus(job)}
    check(len(old)==1000000,'duplicate main texts')
    files=raw/'external2'
    for name in ('validation.parquet','train-00000.parquet'):
        verify(files/name,PIN['external2'][name])
    db=duckdb.connect(config={'threads':1})
    def query(fields,name):
        return db.execute('SELECT '+fields+' FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number',
                          [str(files/name)]).fetchall()
    def pairs(ctx):
        return [(t,norm(' '.join(x))) for t,x in zip(ctx['title'],ctx['sentences'],strict=True)]
    idx={}; titles=collections.defaultdict(set); removed=set()
    def add(ctx):
        for t,b in pairs(ctx):
            if not b:continue
            h=key(b)
            if h in old:
                removed.add(h)
                continue
            i=idx.setdefault(b,len(idx))
            if t: titles[i].add(t)
            if len(idx)==100000:return True
    valid=query('id,question,answer,type,supporting_facts,context','validation.parquet')
    for *_,ctx in valid:add(ctx)
    check(len(idx)==56038,('validation',len(idx)))
    cur=db.execute('SELECT context FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number',
                   [str(files/'train-00000.parquet')])
    while batch:=cur.fetchmany(256):
        if any(add(c) for c, in batch):break
    db.close()
    check(len(idx)==100000,'2Wiki documents')
    banned=prior(order,q)
    cases=[]
    for uid,question,answer,kind,facts,ctx in sorted(valid,key=lambda r:key('ext2-v1-'+r[0])):
        stamp=key(norm(question))
        if stamp in banned:continue
        by=collections.defaultdict(set)
        for title,b in pairs(ctx):by[title].add(b)
        labels=set(facts['title'])
        if len(labels)<2 or any(len(by[t])!=1 for t in labels):continue
        ids={idx.get(next(iter(by[t]))) for t in labels}
        if None in ids or len(ids)!=len(labels):continue
        cases.append([kind,uid,question,[answer],sorted(ids)])
        banned.add(stamp)
    check(len(cases)==11990,'2Wiki pool')
    cases=cases[:2000]
    for name,obj in [('texts',list(idx)),('titles',{i:sorted(v) for i,v in titles.items()}),('cases',cases)]:
        (src/(name+'.json')).write_bytes(json.dumps(obj).encode())
    tok=Tokenizer.from_file(str(raw/'tokenizer.json'))
    tok.enable_truncation(max_length=256)
    texts=list(idx)+['Represent this sentence for searching relevant passages: '+r[2] for r in cases]
    a=np.zeros((102000,256),np.uint16)
    for j in range(0,len(texts),2500):
        for i,b in enumerate(tok.encode_batch(texts[j:j+2500]),j):a[i,:len(b.ids)]=b.ids
    np.save(src/'tokens.npy',a)
    del valid,old,titles,texts,idx,a
    prep.W=work/'wiki'
    prep.inputs(src,raw,prior(order,q),PIN['external2'])
    return len(removed)

def prepare(raw,job,work,study):
    import prepare_transfer
    work.mkdir(parents=True,exist_ok=True)
    order,q=questions(raw,job)
    if study=='enriched':
        prepare_transfer.W=work
        prepare_transfer.prepare(raw,job,corpus(job))
    else:
        n=wiki(raw,job,work,order,q)
        print('2Wiki excluded bodies',n)
    for k,h in PIN[study].items():
        if k.endswith('.npy') or k.endswith('.i32') or k.endswith('.npz'):
            if k=='e5.npy' or (study=='wiki' and k=='bge.npy'):continue
            verify((work if study=='enriched' else work/'wiki')/k,h)
    print('PASS prepared',study,flush=True)

if __name__=='__main__':
    prepare(*[Path(p).resolve() for p in sys.argv[1:4]],sys.argv[4])
