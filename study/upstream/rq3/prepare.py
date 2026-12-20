"""Prepare a read-only cross-platform payload from the existing 1M study. No text is exported."""
from pathlib import Path
import numpy as np, json,hashlib,sys,os,shutil,time
r=Path(__file__).resolve().parent
p=r.parent
sys.path.insert(0,str(p))
from core import check,kit,root,sha,read,log,dbq
check()
d=r/'data';d.mkdir(exist_ok=True)
sys.path.insert(0,str(kit/'live'))
from titles import title_graph
def put(name,a):
    with (d/(name+'.tmp')).open('wb') as f:np.save(f,a,allow_pickle=False)
    (d/(name+'.tmp')).replace(d/(name+'.npy'))
def make_graph():
    g=title_graph(root/'ae_v51/staging')
    offsets=np.zeros(1000001,dtype=np.int64)
    with (d/'neighbors.tmp').open('wb') as f:
        for i in range(1000000):
            v=g[i];del g[i]
            offsets[i+1]=offsets[i]+len(v)
            f.write(v.astype('<i4').tobytes())
            if (i+1)%100000==0:log('CSR',i+1,'edges',offsets[i+1])
    assert (d/'neighbors.tmp').stat().st_size==offsets[-1]*4
    (d/'neighbors.tmp').replace(d/'neighbors.i32')
    put('offsets',offsets)
    (d/'graph.json').write_text(json.dumps({k:sha(d/k) for k in ['offsets.npy','neighbors.i32']}))
if not (d/'graph.json').exists():make_graph()
for k,h in read(d/'graph.json').items():assert sha(d/k)==h
shutil.copyfile(kit/'live/path_expand.py',r/'path_expand.py')
for fname in ['fp32_q.npy','gold.npy','rows.json','config.json']:
    shutil.copyfile(p/fname,d/fname)
db,q=dbq('fp32')
ix=np.r_[0:358,1558:3558]
x=p/'seed11/fp32_exact.npz'
assert sha(x)==read(x.with_suffix('.json'))['sha']
put('exact',np.load(x)['ids'][ix,:5])
rows=read(p/'rows.json')
assert len({rows[i][2] for i in ix})==len(ix)
gold=np.load(d/'gold.npy')[ix]
assert not (set(gold[:358].ravel())&set(gold[358:].ravel()))-{-1}
external={'docs.npy':p/'fp32.npy'}
meta={}
for s in [11,23,37]:
    src=p/'seed11' if s==11 else p/f'paired/s{s}'
    data={}
    for letter in ['C','D','E','fp32_pq']:
        tag=f'{s}_'+('P' if letter=='fp32_pq' else letter)
        m=read(src/(letter+'.json'));meta[tag]=m
        f=src/(letter+'.index')
        assert sha(f)==m['sha']
        external[tag+'.index']=f
        a=dict(np.load(src/(letter+'_eval.npz')))
        if letter=='E':a.update(np.load(p/f'paired/s{s}/E_low_eval.npz'))
        if letter!='fp32_pq':
            order=np.load(src/(letter+'_raw.npz'))['order']
            assert np.array_equal(order,np.random.default_rng(17120000+s).permutation(1000000))
            put(str(s)+'_order',order)
        for key in a:
            name=key if letter=='fp32_pq' else letter+key[1:]
            if name.endswith('_ids'):data[name]=a[key][ix]
            if name.endswith('_paths'):data[name]=a[key][0,ix]
    np.savez_compressed(d/f'{s}_reference.npz',**data)
    log('verified',s)
(d/'build.json').write_text(json.dumps(meta,indent=2))
mapping={k:os.path.relpath(v,r).replace('\\','/') for k,v in external.items()}
(r/'local_paths.json').write_text(json.dumps(mapping,indent=2))
manifest={f.name:sha(f) for f in sorted(d.iterdir()) if f.is_file() and f.suffix!='.tmp'}
manifest.update({k:meta[k.split('.')[0]]['sha'] if k.endswith('.index') else read(p/'fp32_ready.json')['db'] for k in external})
(r/'manifest.json').write_text(json.dumps(manifest,indent=2))
log('READY',len(manifest))
