"""FP16 encoder with the original CUDA attention defaults and length sorting."""
import sys
from shared import HERE,PINS,check,verify,read
from pathlib import Path
import torch,torch.nn.functional as F,numpy as np,time,json,hashlib
p=Path(sys.argv[1])
verify(p/'weights.npz',PINS['weight'])
w={k:torch.from_numpy(v).cuda().half() for k,v in np.load(p/'weights.npz').items()}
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
 lens=(tokens!=0).sum(1); order=np.argsort(lens)
 out=np.empty((len(tokens),384),np.float32)
 for start in range(0,len(order),64):
    idx=order[start:start+64];end=min(256,(int(lens[idx].max())+7)//8*8)
    ids=torch.as_tensor(tokens[idx,:end].astype('int64'),device='cuda')
    out[idx]=forward(ids).cpu().numpy()
 assert np.isfinite(out).all() and np.allclose(np.linalg.norm(out,axis=1),1,atol=1e-5)
 return out


def main():
    check(torch.__version__=='2.4.1+cu121' and torch.cuda.is_available(),'historical CUDA stack')
    mode=sys.argv[2]
    if mode=='wiki':
        source=Path(sys.argv[3])
        verify(source,read(HERE/'extension_pins.json')['external2']['tokens.npy'])
        tokens=np.load(source,mmap_mode='r')
        check(tokens.shape==(102000,256),'2Wiki tokens')
        blocks=(tokens[i:i+10000] for i in range(0,len(tokens),10000))
    else:
        def docs():
            for i in ([100000,990000] if mode=='sample' else range(100000,1000000,10000)):
                f=p/'tokens'/f'{i}.npy'
                verify(f,PINS['blocks'][f.name]['input'])
                yield np.load(f)
        blocks=docs()
    with torch.inference_mode():
        for block in blocks:
            sys.stdout.buffer.write(embed(block).tobytes())
            sys.stdout.buffer.flush()

if __name__=='__main__':main()
