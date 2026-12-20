"""Extract query-aligned SCNet identities only. No code or paths from the archive are executed."""
from pathlib import Path
import hashlib,tarfile,io,json,re,sys
import numpy as np
R=Path(__file__).resolve().parents[1]
archive=Path(sys.argv[1])
with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==json.loads((R/'checks/scnet8/receipt.json').read_bytes())['archive_sha256']
result={}
counts={}
with tarfile.open(archive,'r|gz') as tar:
    for member in tar:
        m=re.fullmatch(r'runs/scnet8-190579/11_[CDEP]/([CDE]\d+|P\d+x\d+)_(1|2|4|8)_serial_(\d+)\.npy',member.name)
        if not m:continue
        name,w,i=m.groups()
        raw=np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False)
        assert raw.shape==(2358,25)
        r=raw[np.argsort(raw[:,0])]
        assert np.array_equal(r[:,0],np.arange(2358))
        y=r[:,5:].astype(np.int32)
        if name in result:assert np.array_equal(result[name],y)
        result[name]=y
        counts[name]=counts.get(name,0)+1
assert len(result)==27 and set(counts.values())=={20}
np.savez_compressed(sys.argv[2],**result)
print('PASS 27 single-index settings, identical IDs across all 540 rounds')
