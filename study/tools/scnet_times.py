"""Extract paired stage times for the serial comparisons in Section 5."""
from pathlib import Path
import numpy as np
import hashlib,json,sys,re,tarfile,io
R=Path(__file__).resolve().parents[1]
src=Path(sys.argv[1])
with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==json.loads((R/'checks/scnet8/receipt.json').read_bytes())['archive_sha256']
times={}
with tarfile.open(src,'r|gz') as t:
    for f in t:
        m=re.fullmatch(r'runs/scnet8-190579/11_(?:E|P|CP)/(E256|P48x200|M_C256_P24x100)_(1|2|4|8)_serial_(\d+)\.npy',f.name)
        if not m:continue
        name,w,rep=m.groups()
        a=np.load(io.BytesIO(t.extractfile(f).read()),allow_pickle=False)[358:]
        a=a[a[:,0].argsort()]
        assert np.array_equal(a[:,0],np.arange(358,2358))
        delta=np.diff(a[:,1:4],axis=1)
        assert delta.min()>0
        times[f'{name}_{w}_{rep}']=delta
assert len(times)==60,len(times)
np.savez_compressed(sys.argv[2],**times)
for k in ('E256','P48x200','M_C256_P24x100'):
    for w in (1,8):
        z=np.stack([times[f'{k}_{w}_{i}'] for i in range(5)])
        print(k,w,z.mean((0,1))/1e6)
