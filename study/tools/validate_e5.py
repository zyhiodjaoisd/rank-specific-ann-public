"""Independently compare FP32 vectors against the local HF BertModel implementation."""
import os
from pathlib import Path
import numpy as np,json,torch,transformers
from transformers import BertModel
from torch.nn import functional as F
W=Path(__file__).resolve().parents[1]/'work/transfer'
torch.set_num_threads(2)
torch.manual_seed(0)
m=BertModel.from_pretrained(str(W/'model'),local_files_only=True,attn_implementation='eager').eval()
x=np.load(W/'tokens.npy',mmap_mode='r')
lens=(x!=0).sum(1)
ids=np.r_[np.arange(8),np.argsort(lens,kind='stable')[-8:],np.linspace(3558,len(x)-1,16,dtype=int)]
y=[]
with torch.no_grad():
    for k in ids:
        row=torch.tensor(x[k,:lens[k]].astype('int64'))[None,:]
        a=m(input_ids=row,attention_mask=torch.ones_like(row)).last_hidden_state.mean(1)
        y.append(F.normalize(a,dim=1).numpy()[0])
ref=np.array(y)
np.savez(W/'independent.npz',rows=ids,ref=ref,torch=torch.__version__,transformers=transformers.__version__)
print(torch.__version__,transformers.__version__,len(ref))
if (W/'e5.npy').exists():
    other=np.load(W/'e5.npy',mmap_mode='r')[ids]
    print('max abs',abs(other-ref).max(),'min cosine',(ref*other).sum(1).min())
    assert abs(other-ref).max()<1e-4 and (ref*other).sum(1).min()>.99999
