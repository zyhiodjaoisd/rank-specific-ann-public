"""Replay 823 SCNet traces locally. No Slurm, Faiss, network or external model needed."""
import argparse,csv,hashlib,io,json,math,tarfile,zipfile
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parents[1]
C=R/'checks/scnet8'
S=C/'summary'
B=R/'upstream/scnet8'
path=C/'traces.npz'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):
    b=io.BytesIO()
    np.save(b,a,allow_pickle=False)
    return hashlib.sha256(b.getbuffer()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def key(row):
    return (int(row['seed']),row['setting'],int(row['workers']),row['mode'])
def generate(src,parts,out):
    # Private staging only. Retain numerical arrays and round hashes, no host or user logs.
    if out.exists():raise FileExistsError(out)
    assert sha(src)==json.loads((C/'receipt.json').read_bytes())['archive_sha256']
    inputs=json.loads((B/'manifest.json').read_bytes())
    from service_inputs import spec
    assert sha(B/'manifest.json')==spec['manifest_sha']
    for f,h in spec['hashes'].items():assert sha(parts/f)==h,f
    with zipfile.ZipFile(parts/'scnet8-11.zip') as z:
        def fetch(name):
            data=z.read(name)
            assert hashlib.sha256(data).hexdigest()==inputs[name]
            return np.load(io.BytesIO(data),allow_pickle=False)
        target=np.r_[0:358,1558:3558]
        gold=fetch('gold.npy')[target]
        exact=fetch('exact.npy')
        q=fetch('fp32_q.npy')[target]
    traces={}
    info={}
    with tarfile.open(src,'r|gz') as tar:
        for e in tar:
            if not e.isfile():continue
            if e.name.endswith('/done.json'):
                for m in json.load(tar.extractfile(e))['rows']:
                    n=e.name[:-9]+m['trace']
                    assert n not in info
                    info[n]=m
            elif e.name.endswith('.npy'):
                assert e.size<500000 and e.name not in traces
                a=np.load(io.BytesIO(tar.extractfile(e).read()),allow_pickle=False)
                assert a.shape==(2358,25) and a.dtype==np.dtype('<i8')
                traces[e.name]=a
    assert len(info)==823 and traces.keys()==info.keys()
    times=[];sets={};pins=[]
    for n,m in sorted(info.items(),key=lambda kv:(*key(kv[1]),kv[1]['rep'])):
        k=key(m)[:2]
        a=traces.pop(n)
        assert digest(a)==m['sha']
        ids=a[np.argsort(a[:,0]),5:].astype('<i4')
        assert np.array_equal(sets.setdefault(k,ids),ids)
        times.append(a[:,:5].copy())
        pins.append(m['sha'])
    assert len(sets)==58
    buf=io.BytesIO()
    h=hashlib.sha256()
    for v in (1,2):
        with zipfile.ZipFile(parts/f'scnet8-v{v}.zip') as z,z.open(f'docs.npy.v{v}') as f:
            while chunk:=f.read(8388608):h.update(chunk);buf.write(chunk)
    assert h.hexdigest()==inputs['docs.npy']
    buf.seek(0)
    db=np.load(buf,allow_pickle=False);buf.close()
    assert db.shape==(1000000,384)
    def distances(ids):
        v=1.-np.einsum('ijd,id->ij',db[ids],q,dtype=np.float64,optimize=False)
        assert np.isfinite(v).all() and v.min()>0
        return np.sort(v,axis=1)
    values=[sets[k] for k in sorted(sets)]
    with out.open('xb') as f:
        np.savez_compressed(f,clocks=np.stack(times),hashes=np.array(pins,dtype='S64'),
            gold=gold,exact=exact,ids=np.stack(values),ref=distances(exact),
            dist=np.stack([distances(a[:,:5]) for a in values]))
    print('Numeric file',out.stat().st_size,sha(out),flush=True)

def verify(src):
    schedule=json.loads((B/'menu.json').read_bytes())['schedule']
    with np.load(src,allow_pickle=False) as z:
        times,hashes,ids,exact,gold,ref,dist=[z[x] for x in ('clocks','hashes','ids','exact','gold','ref','dist')]
    assert times.shape==(823,2358,5) and ids.shape==(58,2358,20)
    assert exact.shape==ref.shape==(2358,5) and gold.shape==(2358,15)
    assert dist.shape==(58,2358,5) and (dist/ref>=1-1e-8).all() and (ref>0).all()
    rows=read(S/'rounds.csv')
    pairs={(*key(r),int(r['rep']),r['pool']):r for r in rows}
    assert len(pairs)==len(rows)==1646
    configs=sorted(set(k[:2] for k in pairs))
    assert len(configs)==58
    lookup={k:i for i,k in enumerate(configs)}
    def same(a,b):
        assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-10),(a,b)
    count=0
    for k,t,h in zip(sorted(set(k[:5] for k in pairs)),times,hashes,strict=True):
        rng=np.random.default_rng(schedule+k[4])
        order=np.r_[rng.permutation(358),rng.permutation(2000)+358]
        assert np.array_equal(order,t[:,0])
        assert digest(np.column_stack((t,ids[lookup[k[:2]],order])))==h.decode(),k
        lanes=k[2]//(2 if k[3]=='split' else 1)
        for pool,a in [('cal',t[:358]),('holdout',t[358:])]:
            row=pairs.pop((*k,pool))
            assert len(a)==int(row['queries'])
            count+=len(a)
            for lane in range(lanes):
                u=a[a[:,4]==lane]
                u=u[u[:,1].argsort()]
                assert len(u)>0 and (u[1:,1]>=u[:-1,3]).all()
            assert a[:,4].min()==0 and a[:,4].max()==lanes-1
            ann=a[:,2]-a[:,1];end=a[:,3]-a[:,1]
            assert ((ann>0)&(ann<end)).all()
            for name,v in [('ann_',ann),('',end),('expand_',end-ann)]:
                if name!='expand_':same(row[name+'p50_ms'],np.median(v)*1e-6)
                same(row[name+'p95_ms'],np.quantile(v,.95)*1e-6)
            same(row['qps'],len(a)*1e9/(a[:,3].max()-a[:,1].min()))
    assert not pairs and count==1940634
    for f,sl in [('calibration',slice(0,358)),('operating_points',slice(358,None))]:
        records=read(S/(f+'.csv'))
        assert len(records)==175 and {key(r) for r in records}=={key(r) for r in rows}
        for row in records:
            j=lookup[key(row)[:2]]
            x,y=ids[j,sl,:5],ids[j,sl,5:]
            hit=(x[:,:,None]==exact[sl,None,:]).any(axis=1)
            covered=((y[:,:,None]==gold[sl,None,:]).any(axis=1)|(gold[sl]<0)).all(axis=1)
            same(row['full'],covered.sum())
            for field,scores in [('r1_pct',x[:,0]==exact[sl,0]),('r5_pct',hit),('first_in_five_pct',hit[:,0]),('coverage_pct',covered)]:
                same(row[field],round(100*float(scores.mean()),7))
            same(row['i5'],np.mean(1./np.mean(dist[j,sl]/ref[sl],axis=1)))
    print('PASS 823 reconstructed NPY hashes, 1940634 requests, 1646 round rows, 350 quality rows incl. I5')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--derive',type=Path,nargs=3,metavar=('RESULT_TAR_GZ','PARTS_DIR','NEW_NPZ'))
    args=p.parse_args()
    if args.derive:
        generate(*args.derive)
        verify(args.derive[-1])
    else:
        assert sha(path)==(C/'traces.sha256').read_text('ascii').split()[0]
        verify(path)
