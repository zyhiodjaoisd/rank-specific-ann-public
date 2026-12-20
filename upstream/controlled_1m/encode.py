from pathlib import Path
import torch,torch.nn.functional as F,numpy as np,time,json,hashlib
import sys
import os,platform
p=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
cfg=read(p/'config.json')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
model=p.parents[2]/'weights_verified.npz'
assert sha(model)==cfg['weight']
assert torch.cuda.is_available() and torch.__version__=='2.4.1+cu121'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
torch.set_num_threads(1)
torch.manual_seed(cfg['seed'])
assert not torch.backends.cuda.matmul.allow_tf32
assert os.environ['NVIDIA_TF32_OVERRIDE']=='0' and not torch.is_autocast_enabled()
assert cfg['encoder_batch']==64
print(torch.__version__,torch.cuda.get_device_name(0),torch.cuda.mem_get_info(),flush=True)
w={k:torch.from_numpy(v).cuda().float() for k,v in np.load(model).items()}
def norm(x,k):
 return F.layer_norm(x,(384,),w[k+'.weight'],w[k+'.bias'],1e-12)
layers=[]
for j in range(12):
 names=['attention.self.query','attention.self.key','attention.self.value','attention.output.dense','intermediate.dense','output.dense']
 offset=1525+13*j
 mats=[w['onnx::MatMul_'+str(offset+i)] for i in [0,1,4,10,11,12]]
 key='encoder.layer.'+str(j)+'.'
 biases=[w[key+n+'.bias'] for n in names]
 layers.append((torch.cat(mats[:3],1),torch.cat(biases[:3]),mats[3:],biases[3:],key))
def forward(ids):
 b,l=ids.shape
 x=norm(w['embeddings.word_embeddings.weight'][ids]+w['embeddings.position_embeddings.weight'][:l]+w['embeddings.token_type_embeddings.weight'][0],'embeddings.LayerNorm')
 mask=(ids!=0)[:,None,None,:]
 for a,bias,mat,bs,k in layers:
    q,key,v=(x@a+bias).view(b,l,3,12,32).permute(2,0,3,1,4).unbind(0)
    z=F.scaled_dot_product_attention(q,key,v,attn_mask=mask).transpose(1,2).reshape(b,l,384)
    x=norm(x+(z@mat[0]+bs[0]),k+'attention.output.LayerNorm')
    x=norm(x+(F.gelu(x@mat[1]+bs[1])@mat[2]+bs[2]),k+'output.LayerNorm')
 return F.normalize(x[:,0].float(),dim=1)
def embed(tokens):
 lens=(tokens!=0).sum(1); order=np.argsort(lens,kind='stable')
 out=np.empty((len(tokens),384),np.float32)
 for start in range(0,len(order),64):
    idx=order[start:start+64];end=min(256,(int(lens[idx].max())+7)//8*8)
    ids=torch.as_tensor(tokens[idx,:end].astype('int64'),device='cuda')
    out[idx]=forward(ids).cpu().numpy()
 assert np.isfinite(out).all() and np.allclose(np.linalg.norm(out,axis=1),1,atol=1e-5)
 return out



def publish(f,x):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2));tmp.replace(f)
def save(f,x):
    tmp=f.with_suffix('.tmp.npy');np.save(tmp,x);tmp.replace(f)
def wait(f):
    start=time.time()
    while not f.exists():
        if time.time()-start>420:raise RuntimeError(str(f))
        time.sleep(2)
def run():
    out=p/'encoded';out.mkdir(exist_ok=True)
    env=dict(torch=torch.__version__,platform=platform.platform(),gpu=torch.cuda.get_device_name(0),numpy=np.__version__,precision=torch.get_float32_matmul_precision(),tf32=False,model=sha(model),script=sha(Path(__file__)),config=sha(p/'config.json'))
    if (out/'stack.json').exists():assert read(out/'stack.json')==env
    else:publish(out/'stack.json',env)
    src=p/'tokens/queries.npy'
    assert sha(src)==read(p/'input.json')['hashes']['queries.npy']
    q=embed(np.load(src));old=np.load(p/'mixed_q.npy')
    cos=np.sum(q*old,axis=1)
    print('FP32 queries',q.shape,'min cosine to CPU',cos.min(),'median',np.median(cos),flush=True)
    assert q.dtype==np.float32 and cos.min()>.9999
    if (p/'fp32_q.npy').exists():assert np.array_equal(q,np.load(p/'fp32_q.npy'))
    else:save(p/'fp32_q.npy',q)
    old=np.memmap(p.parent/'ae_v51/work/main/base.100M.fvecs',np.float32,'r').reshape(-1,385)[:,1:]
    stats={}
    for i in range(0,1000000,10000):
        f=p/f'tokens/{i}.npy';wait(f)
        dest=out/f'{i}.npy';receipt=out/f'{i}.json'
        if receipt.exists():
            r=read(receipt)
            assert r['output']==sha(dest) and r['input']==sha(f)
        else:
            t=time.monotonic()
            a=np.load(f);assert a.shape==(10000,256)
            if i==0:
                test=embed(a[:64])
                print('doc check',np.min(np.sum(test*old[:64],axis=1)),flush=True)
                assert np.min(np.sum(test*old[:64],axis=1))>.9999
            b=embed(a)
            v=np.sum(b*old[i:i+len(a)],axis=1)
            assert v.min()>.97 and b.dtype==np.float32
            save(dest,b)
            r=dict(input=sha(f),output=sha(dest),cos_min=float(v.min()),cos_mean=float(v.mean()),seconds=round(time.monotonic()-t,3),peak_vram=torch.cuda.max_memory_allocated())
            publish(receipt,r)
            print('encoded',i+10000,r['seconds'],'sec/block',r['cos_min'],r['peak_vram'],flush=True)
        stats[f.name]=r
    wait(p/'tokens.json')
    assert {k:r['input'] for k,r in stats.items()}==read(p/'tokens.json')
    dst=p/'fp32.npy'
    if not dst.exists():
        tmp=p/'fp32.stage.npy'
        db=np.lib.format.open_memmap(tmp,mode='w+',shape=(1000000,384),dtype=np.float32)
        for i in range(0,len(db),10000):db[i:i+10000]=np.load(out/f'{i}.npy')
        db.flush();del db;tmp.replace(dst)
    db=np.load(dst,mmap_mode='r')
    for i in range(0,len(db),10000):assert np.array_equal(db[i:i+10000],np.load(out/f'{i}.npy'))
    h=hashlib.sha256()
    with dst.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    publish(p/'fp32_ready.json',dict(db=h.hexdigest(),queries=sha(p/'fp32_q.npy'),stack=env,blocks=stats))
    print('PASS all FP32 blocks',flush=True)
if __name__=='__main__':
    with torch.inference_mode():run()

