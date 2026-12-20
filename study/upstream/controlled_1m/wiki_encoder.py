"""Run only after the main million. Same FP32 encoder and cached 2Wiki tokens."""
from encode import *
data=p.parent/'ae_v51/work/external/external2'
source=data/'tokens.npy'
assert sha(source)==read(p.parent/'revision_eab_v6/kit/rebuild/hashes.json')['external2/tokens.npy']
t=np.load(source,mmap_mode='r')
assert t.shape==(102000,256)
old=np.load(data/'vectors.npy',mmap_mode='r')
with torch.inference_mode():
    out=p/'wiki';out.mkdir(exist_ok=True)
    for i in range(0,len(t),10000):
        dst=out/f'{i}.npy'
        if not dst.exists():save(dst,embed(t[i:i+10000]))
        a=np.load(dst)
        v=(a*old[i:i+len(a)]).sum(1)
        assert v.min()>.97
        print('wiki',i+len(a),'minimum cosine',v.min(),flush=True)
    commitfile=out/'complete.json'
    publish(commitfile,{f.name:sha(f) for f in out.glob('*.npy')})

