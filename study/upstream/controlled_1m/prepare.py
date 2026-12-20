"""Recreate original row order, labels and input tokens. No question text exported."""
from pathlib import Path
import json,sys,hashlib,os,re,platform
here=Path(__file__).resolve().parent
root=here.parent
s=root/'ae_v51/staging'
sys.path.insert(0,str(root/'revision_eab_v6/kit/live'))
from common import *
import duckdb,tokenizers
def rd(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def key(s):return hashlib.sha256(s.encode()).hexdigest()
def fix(f,obj):
    if f.exists():assert rd(f)==obj,f
    else:f.write_text(json.dumps(obj,indent=2))
cfg=rd(here/'config.json')
cache=here/'tokens';cache.mkdir(exist_ok=True)
def put(f,x):
    if f.exists():assert np.array_equal(np.load(f),x)
    else:write_array(f,x)
manifest=rd(kit/'corpus/inputs.json')
for n in ('bge.onnx','tokenizer.json'):check_model(s,n)
for n in ('musique.jsonl','hotpot_train0.parquet'):assert sha(s/n)==manifest['sources'][n]
base=root/'ae_v51/work/main/base.100M.fvecs'
assert sha(base)==rd(kit/'rebuild/million_hashes.json')[base.name]
assert sha(root.parents[1]/'weights_verified.npz')==cfg['weight']
tok=tokenizers.Tokenizer.from_file(str(s/'tokenizer.json'))
tok.enable_truncation(max_length=256);tok.no_padding()
def tokens(text):
    a=np.zeros((len(text),256),np.uint16)
    for j,b in enumerate(tok.encode_batch(text)):a[j,:len(b.ids)]=b.ids
    return a
db=duckdb.connect(config={'threads':3})
hot={key(k):q for k,q in db.execute('select id,question from read_parquet(?)',[str(s/'hotpot_train0.parquet')]).fetchall()}
mus={}
with (s/'musique.jsonl').open(encoding='utf-8') as f:
    for r in map(json.loads,f):mus[key(r['id'])]=r['question']
v8=rd(root/'holdout_v8/main_sample.json')
order=rd(kit/'live/cal_order.json')+rd(kit/'live/question_order.json')+[['hotpot',x[0]] for x in v8]
texts=[{'hotpot':hot,'musique':mus,'fresh':hot}[d][u] for d,u in order]
norm=[key(re.sub(r'[\W_]+','',q.casefold())) for q in texts]
assert norm[-2000:]==[x[1] for x in v8]
assert len(order)==len({u for d,u in order})==3558
qtime=np.load(kit/'live/timing_inputs.npz')
main=np.load(kit/'sensitivity/main_input.npz')
assert np.array_equal(qtime['gold'][358:],main['gold'][:800])
extra=np.full((2000,15),-1,np.int64)
for i,row in enumerate(v8):extra[i,:len(row[3])]=row[3]
gold=np.vstack((qtime['gold'][:358],main['gold'],extra))
q=np.vstack((qtime['q'],np.load(kit/'rebuild/q.npy'),np.load(root/'holdout_v8/main_q.npy')))
assert q.shape==(3558,384) and (gold>=0).sum(1).min()>=2 and gold.max()<1000000
put(here/'gold.npy',gold);put(here/'mixed_q.npy',q)
put(cache/'queries.npy',tokens(['Represent this sentence for searching relevant passages: '+q for q in texts]))
fix(here/'rows.json',[[d,k,n] for (d,k),n in zip(order,norm)])
fix(here/'input.json',dict(n=len(order),unique_text=len(set(norm)),logical_sha=manifest['logical_sha256'],python=platform.python_version(),numpy=np.__version__,duckdb=duckdb.__version__,tokenizers=tokenizers.__version__,hashes={f.name:sha(f) for f in [s/'bge.onnx',s/'tokenizer.json',here/'rows.json',here/'gold.npy',here/'mixed_q.npy',cache/'queries.npy',base]}))
print('queries OK',len(order),len(set(norm)),flush=True)
chunk=[];sizes={}
for i,body in corpus(s):
    chunk.append(body)
    if len(chunk)==10000:
        start=i-9999
        a=tokens(chunk);chunk=[]
        if start>=100000:assert np.array_equal(a,np.load(root.parents[1]/f'tokens{start}.npy')),start
        f=cache/f'{start}.npy';put(f,a);sizes[f.name]=sha(f)
        print('tokens',i+1,flush=True)
fix(here/'tokens.json',sizes)
print('PASS full passage digest and cached 900k tokens',flush=True)

