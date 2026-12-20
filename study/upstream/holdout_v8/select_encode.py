"""Select before inference. No query/answer strings in the public sample manifest."""
from pathlib import Path
import csv,gzip,hashlib,json,collections,re,sys
import duckdb,numpy as np
p=Path(__file__).resolve().parent
root=p.parent
kit=root/"revision_eab_v6/kit"
s=root/"ae_v51/staging"
e=root/"ae_v51/work/external/external2"
def read(f):return json.loads(f.read_text(encoding="utf-8-sig"))
def sha(f):
    with f.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
def key(v):return hashlib.sha256(v.encode("utf8")).hexdigest()
def norm(t):return re.sub(r"[\W_]+","",t.casefold())
def body(t):return " ".join(t.lower().split())
def save(f,obj):
    b=json.dumps(obj,indent=1,sort_keys=True).encode()
    if f.exists():assert f.read_bytes()==b
    else:f.write_bytes(b)
for line in (p/"lock.sha256").read_text().splitlines():
    h,k=line.split("  ");assert sha(p/k)==h
src=read(kit/"corpus/inputs.json")
ext=read(kit/"rebuild/hashes.json")
for f in ["hotpot_train0.parquet","musique.jsonl","validation.parquet"]:
    assert sha(s/f)==src["sources"][f]
for f in ["validation.parquet","texts.json","cases.json"]:
    assert sha(e/f)==ext["external2/"+f]
old=read(root/"fresh400/audit.json")
uid=set(old["prior_ids"])
prior=read(root/"path1200/cases.json")
fresh=read(root/"fresh400/sample.json")
prev=read(e/"cases.json")
uid.update(t[1] for t in prior+prev)
uid.update(t[0] for t in fresh)
qseen={norm(t[2]) for t in prior+prev}
qseen.update(norm(t[1]) for t in fresh)
docs=set(old["prior_docs"])|{j for t in prior for j in t[-1]}
docs.update(j for t in fresh for j in t[3])
old_e={j for t in prev for j in t[-1]}
for name in ["audit_dec10","million_fresh","holdout","audit96"]:
    for u,q,*_ in read(root/name/"hybrid-rag/manifest.json"):uid.add(u);qseen.add(norm(q))
for name in ["real_transfer","joint_softmax/cal","joint_softmax/audit"]:
    with (root/name/"questions.csv").open() as f:
        for r in csv.DictReader(f):uid.add(r["qid"])
for u,q in duckdb.read_parquet(str(s/"validation.parquet")).select("id,question").fetchall():
    uid.add(u);qseen.add(norm(q))
for line in (s/"musique.jsonl").read_text(encoding="utf8").splitlines():
    z=json.loads(line);uid.add(z["id"]);qseen.add(norm(z["question"]))
for r in read(root/"hotpot100.json"):qseen.add(norm(r["question"]))
for block in (root/"gold_with_3_distractors.txt").read_text(encoding="utf8").split("# METADATA: ")[1:]:
    uid.add(json.loads(block.splitlines()[0])["qid"]);qseen.add(norm(block.split("\nQ: ",1)[1].split("\nA: ",1)[0]))
train=dict(duckdb.read_parquet(str(s/"hotpot_train0.parquet")).select("id,question").fetchall())
qseen.update(norm(train[u]) for u in uid if u in train)
oldhash={k for f in ["question_order.json","cal_order.json"] for _,k in read(kit/"live"/f)}
with (root/"real_corpus_intake/question_mapping.csv").open() as f:rows=list(csv.DictReader(f))
assert all(r["qid"] in uid for r in rows if r["split"])
for r in rows:
    if r["qid"] in uid or key(r["qid"]) in oldhash:docs.update(json.loads(r["doc_ids"]))
main=[]
for r in rows:
    if r["status"]!="eligible":continue
    u=r["qid"];q=train[u]
    assert key(body(q))==r["question_hash"]
    main.append((u,q,r["kind"],json.loads(r["doc_ids"])))
index={t:i for i,t in enumerate(read(e/"texts.json"))}
assert len(index)==100000
external=[]
for u,q,t,g,ctx in duckdb.read_parquet(str(e/"validation.parquet")).select("id,question,type,supporting_facts,context").fetchall():
    by=collections.defaultdict(set)
    for title,txt in zip(ctx["title"],ctx["sentences"],strict=True):by[title].add(body(" ".join(txt)))
    required=set(g["title"])
    if len(required)<2 or any(len(by[k])!=1 for k in required):continue
    ids={index.get(next(iter(by[k]))) for k in required}
    if None not in ids and len(ids)==len(required):external.append((u,q,t,sorted(ids)))
tagged={};audit={}
for tag,pool,banned in [("main",main,docs),("external",external,old_e)]:
    used=set();chosen=[];count=collections.Counter()
    for u,q,t,labels in sorted(pool,key=lambda r:key("hold8/"+tag+"/"+r[0])):
        if u in uid or key(u) in oldhash:count["prior_id"]+=1;continue
        if norm(q) in qseen:count["duplicate_text"]+=1;continue
        if banned.intersection(labels):count["prior_support"]+=1;continue
        if used.intersection(labels):count["shared_support"]+=1;continue
        assert len(set(labels))==len(labels)>=2
        chosen.append((u,q,t,labels));used.update(labels);qseen.add(norm(q));uid.add(u)
        if len(chosen)==2000:break
    assert chosen and not used.intersection(banned) and len(used)==sum(len(z[3]) for z in chosen)
    tagged[tag]=chosen
    audit[tag]=dict(mapped=len(pool),prior_docs=len(banned),screened=sum(count.values())+len(chosen),excluded_before_stop=dict(count),selected=len(chosen),unique_supports=len(used),types=dict(collections.Counter(z[2] for z in chosen)))
    print(tag,audit[tag],flush=True)
# Independently verify Hotpot support mappings against the indexed text.
want={u:l for u,_,_,l in tagged["main"]}
targets={i for v in want.values() for i in v}
texts={};digest=hashlib.sha256()
with gzip.open(s/"real_corpus_intake/passages_1m.jsonl.gz","rt",encoding="utf8") as f:
    for i,line in enumerate(f):
        digest.update(line.encode())
        if i in targets:
            j,_,t,*_=json.loads(line);assert i==j;texts[t]=j
assert digest.hexdigest()==src["logical_sha256"] and len(targets)==len(texts)
cursor=duckdb.connect().execute("select id,supporting_facts,context from read_parquet(?)",[str(s/"hotpot_train0.parquet")])
while batch:=cursor.fetchmany(256):
    for u,g,c in batch:
        if u not in want:continue
        found=set()
        for title,j in zip(g["title"],g["sent_id"],strict=True):
            lines=c["sentences"][c["title"].index(title)]
            assert lines[j].strip()
            found.add(texts[body(" ".join(lines))])
        assert found==set(want.pop(u))
assert not want
save(p/"audit.json",audit)
for tag,chosen in tagged.items():
    save(p/(tag+"_sample.json"),[[key(u),key(norm(q)),t,l] for u,q,t,l in chosen])
save(p/"sample.sha256.json",{n:sha(p/n) for n in ["audit.json","main_sample.json","external_sample.json","rule.py","protocol.md","select_encode.py"]})
print("Sample frozen",sha(p/"sample.sha256.json"),flush=True)
import onnxruntime as ort
from tokenizers import Tokenizer
from concurrent.futures import ThreadPoolExecutor
for file in ["tokenizer.json","bge.onnx"]:assert sha(s/file)==ext[file]
tok=Tokenizer.from_file(str(s/"tokenizer.json"));tok.enable_truncation(max_length=256)
opts=ort.SessionOptions();opts.intra_op_num_threads=1
model=ort.InferenceSession(str(s/"bge.onnx"),opts,providers=["CPUExecutionProvider"])
def encode(q):
    b=tok.encode("Represent this sentence for searching relevant passages: "+q)
    data={"input_ids":b.ids,"attention_mask":b.attention_mask,"token_type_ids":b.type_ids}
    v=model.run(None,{k.name:np.array([data[k.name]],np.int64) for k in model.get_inputs()})[0][0,0]
    return v/np.linalg.norm(v)
for tag,chosen in tagged.items():
    with ThreadPoolExecutor(3) as pool:q=np.stack(list(pool.map(encode,[r[1] for r in chosen])))
    assert q.shape==(len(chosen),384) and np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-5)
    np.save(p/(tag+"_q.npy"),q)
    print(tag,"queries encoded",flush=True)

