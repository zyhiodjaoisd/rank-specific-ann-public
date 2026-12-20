"""Recreate the original files byte-for-byte. Default mode hashes bytes without writing them."""
import contextlib, hashlib, io, json, os, shutil, sys, zipfile
from pathlib import Path
import numpy as np

spec = {
    "hashes": {
        "scnet8-11.zip": "8361a4c51bcd109ea003628adeac625f4c8a76eb86c07df0ff8b27747da85681",
        "scnet8-23.zip": "1a6111f6ac94cbc671e3da90e6e39d56abb8cfc1605c95cf733d4ca943381926",
        "scnet8-37.zip": "16b5176f946a5450b2173b1cd0926309c600b938f3d18dbcc36a16e117862607",
        "scnet8-v1.zip": "a22f9d92b5f91d1c57037de84d366414bb2e370949d1e964c9e86171dd00f84f",
        "scnet8-v2.zip": "4dece92bd31ba2340b3771988f1676d72181b061a33f75b0e020b63ce9da2660"
    },
    "manifest_sha": "f387299a5dfabf4eb88e4d90b151088c65c58a879e8e17fef0c9c509c7c2e41f",
    "raw_bytes": 17477628904,
    "transfer_bytes": 2924275085
}
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def rebuild(archive_root, manifest, dest=None):
    if not __debug__ or sha(manifest)!=spec['manifest_sha']:
        raise ValueError('unrecognized manifest or optimized interpreter')
    expected = json.loads(manifest.read_bytes())
    assert len(expected)==28
    writing = dest is not None
    if writing:
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        if shutil.disk_usage(dest.parent).free < spec['raw_bytes'] + 3*1024**3:
            raise ValueError('insufficient space for data and traces')
        staging = dest.with_name('data.partial.'+str(os.getpid()))
        staging.mkdir(mode=0o700)
    verified={}
    total=0
    with contextlib.ExitStack() as stack:
        content={}
        for name,h in spec['hashes'].items():
            f=archive_root/name
            if sha(f)!=h:raise ValueError('ZIP hash mismatch '+name)
            z=stack.enter_context(zipfile.ZipFile(f))
            for info in z.infolist():
                assert info.filename not in content
                content[info.filename]=z
        def blocks(name):
            with content.pop(name).open(name) as src:
                while data:=src.read(8*1024*1024):
                    yield data
        def consume(name, chunks, keep=False):
            nonlocal total
            assert name in expected and name not in verified and Path(name).name==name
            digest=hashlib.sha256()
            buf=io.BytesIO() if keep else None
            with ((staging/name).open('xb') if writing else contextlib.nullcontext()) as dst:
                for b in chunks:
                    digest.update(b)
                    total+=memoryview(b).nbytes
                    if keep:buf.write(b)
                    if writing:dst.write(b)
            if digest.hexdigest()!=expected[name]:raise ValueError('input SHA-256 differs '+name)
            verified[name]=digest.hexdigest()
            if keep:
                buf.seek(0)
                return np.load(buf,allow_pickle=False)
        def document_parts():
            yield from blocks('docs.npy.v1')
            yield from blocks('docs.npy.v2')
        docs=consume('docs.npy',document_parts(),True)
        assert docs.dtype==np.float32 and docs.shape==(1_000_000,384) and docs.flags.c_contiguous
        for seed in ('11','23','37'):
            order=consume(seed+'_order.npy',blocks(seed+'_order.npy'),True)
            assert np.array_equal(np.sort(order), np.arange(len(docs)))
            def index_parts(name):
                yield from blocks(name+'.head')
                for i in range(0,len(order),8192):
                    yield docs[order[i:i+8192]]
            for arm in 'CDE':
                name=seed+'_'+arm+'.index'
                consume(name,index_parts(name))
            print('Verified original HNSW index bytes, seed',seed,flush=True)
        for name in sorted(set(expected)-set(verified)):
            consume(name,blocks(name))
        assert not content and expected==verified and total==spec['raw_bytes']
    if writing:
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        staging.rename(dest)
    print('INPUTS_OK',len(verified),total,'materialized' if writing else 'stream validation',flush=True)
    return verified


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('parts',type=Path,help='directory holding the five frozen SCNet data ZIPs')
    ap.add_argument('--dest',type=Path,help='optional NEW directory to materialize all 28 files')
    args=ap.parse_args()
    base=Path(__file__).resolve().parents[1]
    assert spec==json.loads((base/'protocols/scnet8/transfer.json').read_bytes())
    rebuild(args.parts,base/'upstream/scnet8/manifest.json',args.dest)
