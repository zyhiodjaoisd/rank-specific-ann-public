"""E5-base-v2, normalized masked mean. No remote code. Separate GPU environment."""
import os,sys,time,hashlib,json,math
from pathlib import Path
import torch,torch.nn.functional as F
import numpy as np
R=Path(__file__).resolve().parents[1]
W=Path(os.environ['ANN_TRANSFER_DIR']) if 'ANN_TRANSFER_DIR' in os.environ else R/'work/transfer'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def load(path):
    assert sha(path)=='d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693'
    with path.open('rb') as f:
        hd=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        offset=f.tell();z={}
        for k,v in hd.items():
            if k=='__metadata__' or k=='embeddings.position_ids' or k.startswith('pooler.'):continue
            assert v['dtype']=='F32'
            a,b=v['data_offsets'];f.seek(offset+a)
            z[k]=torch.from_numpy(np.frombuffer(f.read(b-a),'<f4').copy().reshape(v['shape'])).cuda()
    assert len(z)==197
    return z
@torch.inference_mode()
def encode(tokens,directory=W):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    assert os.environ['NVIDIA_TF32_OVERRIDE']=='0' and not torch.is_autocast_enabled()
    torch.cuda.set_per_process_memory_fraction(.16)
    w=load(Path(os.environ.get('ANN_E5_DIR',W/'model'))/'model.safetensors')
    def norm(x,k):return F.layer_norm(x,(768,),w[k+'.weight'],w[k+'.bias'],1e-12)
    def lin(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
    def forward(ids):
        b,l=ids.size()
        u=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:l]
        x=norm(u,'embeddings.LayerNorm')
        mask=(ids!=0)
        for j in range(12):
            k=f'encoder.layer.{j}.'
            q,t,v=[lin(x,k+'attention.self.'+a).view(b,l,12,64).transpose(1,2) for a in ['query','key','value']]
            a=F.scaled_dot_product_attention(q,t,v,attn_mask=mask[:,None,None,:]).transpose(1,2).reshape(b,l,768)
            y=norm(x+lin(a,k+'attention.output.dense'),k+'attention.output.LayerNorm')
            x=norm(y+lin(F.gelu(lin(y,k+'intermediate.dense')),k+'output.dense'),k+'output.LayerNorm')
        return F.normalize((x*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True),dim=1)
    print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
    lengths=(tokens!=0).sum(1)
    order=np.argsort(lengths,kind='stable')
    assert tokens.shape in [(69094,512),(103024,512)]
    vec=np.empty((len(order),768),np.float32)
    start=time.monotonic()
    i=0;next_log=1024
    while i<len(order):
        end=min(512,(int(lengths[order[min(i+15,len(order)-1)]])+7)//8*8)
        n=16 if end<=192 else (8 if end<=320 else 3)
        row=order[i:i+n];inp=torch.as_tensor(tokens[row,:end].astype('int64'),device='cuda')
        vec[row]=forward(inp).cpu().numpy()
        i+=len(row)
        if i>=next_log or i==len(order):
            print(i,end,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
            next_log+=4096
        if time.monotonic()-start>5400:raise TimeoutError
    assert np.isfinite(vec).all() and np.max(abs(np.linalg.norm(vec,axis=1)-1))<1e-5
    np.save(directory/'e5.npy',vec)
    print('saved',sha(directory/'e5.npy'),flush=True)
if __name__=='__main__':
    root=W/'wiki' if '--wiki' in sys.argv else W
    encode(np.load(root/'tokens.npy',mmap_mode='r'),root)
