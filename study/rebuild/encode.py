"""Reproduce the pinned FP32 BGE math. Only this script uses the CUDA environment."""
import os, sys, io, time, hashlib, platform
from pathlib import Path
from shared import check, put, verify, sha, PINS, save_array, read
out = Path(sys.argv[1]).resolve()
os.environ.update(NVIDIA_TF32_OVERRIDE="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                  CUDA_CACHE_PATH=str(out / "cuda_cache"), MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np, torch, torch.nn.functional as F

cfg = dict(seed=11, encoder_batch=64)
model = out / "weights.npz"
verify(model, PINS["weight"])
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




def blocksha(block):
    buf = io.BytesIO()
    np.save(buf, block, allow_pickle=False)
    return hashlib.sha256(buf.getbuffer()).hexdigest()

def documents():
    target = out / "fp32.npy"
    partial = out / "fp32.partial.npy"
    progress = out / "progress.json"
    state = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, numpy=np.__version__,
                 python=platform.python_version(), weight=sha(model), tf32=False, blocks={})
    if target.exists():
        verify(target, PINS["db"])
        return
    if progress.exists():
        old = read(progress)
        check(partial.exists() and all(old[k] == v for k,v in state.items() if k != "blocks"), "Different stack")
        state = old
    mode = "r+" if partial.exists() else "w+"
    db = np.lib.format.open_memmap(partial, mode=mode, shape=(1000000,384), dtype=np.float32)
    check(db.shape == (1000000,384) and db.dtype == np.float32, "matrix")
    for start in range(0,1000000,10000):
        name = str(start)+".npy"
        token = out / "tokens" / name
        wait = time.monotonic()
        while not token.exists() and time.monotonic()-wait < 600:
            time.sleep(2)
        pin = PINS["blocks"][name]
        verify(token, pin["input"])
        dst = db[start:start+10000]
        if name in state["blocks"]:
            check(blocksha(dst) == pin["output"], ("checkpoint", name))
            del dst
            continue
        t = time.monotonic()
        dst[:] = embed(np.load(token, allow_pickle=False))
        sig = blocksha(dst)
        check(sig == pin["output"], ("FP32 drift",name,sig,pin["output"]))
        del dst
        db.flush()
        seconds = round(time.monotonic()-t, 3)
        state["blocks"][name] = dict(seconds=seconds, sha256=sig)
        put(progress, state)
        print("FP32", start+10000, seconds, "sec", flush=True)
    del db
    check(read(out / "corpus.json")["logical_sha"] == PINS["logical_sha"], "corpus")
    verify(partial, PINS["db"])
    partial.replace(target)
    print("PASS FP32", PINS["db"])

def queries():
    path = out / "tokens" / "queries.npy"
    verify(path, PINS["inputs"]["queries.npy"])
    save_array(out / "fp32_q.npy", embed(np.load(path, allow_pickle=False)), PINS["queries"])
    print("PASS queries", PINS["queries"])

if __name__ == "__main__":
    with torch.inference_mode():
        {"documents": documents, "queries": queries}[sys.argv[2]]()
