"""Re-run width and IVF-Flat controls from a complete, verified three-seed main job."""
import os, sys, json, hashlib, argparse
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
ROOT=Path(__file__).resolve().parent

def require(ok, msg):
    if not ok:raise ValueError(msg)

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(src,job,out):
    if not __debug__:raise RuntimeError('Use Python without -O')
    if out.exists():raise FileExistsError(out)
    require(not any(out.is_relative_to(d) for d in (src,job,ROOT)),'write outside all input directories')
    sys.path.insert(0,str(src/'tools'))
    from run_boundaries import rerun,flat
    import boundaries as b
    pins=json.loads((src/'rebuild/pins.json').read_bytes())
    for k,h in {**pins['graph'],'fp32.npy':pins['db'],'fp32_q.npy':pins['queries'],
                **{k:pins['inputs'][k] for k in ['gold.npy','rows.json']}}.items():
        require(sha(job/k)==h,k)
    out.mkdir(parents=True)
    db=np.load(job/'fp32.npy',mmap_mode='r')
    q=np.load(job/'fp32_q.npy')
    off=np.load(job/'offsets.npy')
    nb=np.memmap(job/'neighbors.i32',dtype='<i4',mode='r')
    require((db.shape,q.shape,len(off),off[-1])==((1000000,384),(3558,384),1000001,len(nb)),'dimensions')
    class Graph:
        def __getitem__(self,i):return nb[off[i]:off[i+1]]
    graph=Graph()
    with np.load(job/'fp32_exact.npz') as z:e=z['ids'][:,:5]
    require(np.array_equal(np.load(job/'exact.npy')[:,:5],e[np.r_[0:358,1558:3558]]),'exact IDs')
    def traces(s):
        h,p=({} for _ in range(2))
        for arm,k,d in [('E','H256',h),('P','P128x400',p)]:
            path=job/f'{s}_{arm}_eval.npz'
            with np.load(path) as z:
                for field in ['ids','direct','paths']:d[k+'_'+field]=z[k+'_'+field]
        return e,h,p
    def hits(a):return int(b.hit(a[:358],e[:358]).sum())
    for s in (11,23,37):
        _,h,p=traces(s)
        for side,z,k in [('H',h,'H256'),('P',p,'P128x400')]:
            ids,direct=z[k+'_ids'],z[k+'_direct']
            require(np.array_equal(ids,direct[:,:5]),'direct five')
            values={}
            for count,x in [(5,ids),(15,direct)]:
                for width in [2,1,3,5]:
                    result=rerun(x,q,db,graph,width)
                    if count==5 and width==2:require(np.array_equal(result,z[k+'_paths'][0]),'native traversal')
                    values[f'k{count}_s{width}']=result
                print('width',s,side,count,flush=True)
            np.savez_compressed(out/f'width{s}{side}.npz',**values)
        idx=job/f'{s}_P.index'
        require(sha(idx)==pins['index'][str(s)]['P']['sha'],'strict PQ identity')
        lib=flat(idx,db,q)
        m=hits(h['H256_ids'])
        valid=[(abs(m-hits(x)),int(k[1:]),k) for k,x in lib.items()
               if 965*1790<=1000*min(m,hits(x)) and 1000*max(m,hits(x))<=985*1790 and 100*abs(m-hits(x))<=1790]
        for k in sorted({'F128'}|({min(valid)[2]} if valid else set())):
            lib[k+'_paths']=rerun(lib[k],q,db,graph,2)
        np.savez_compressed(out/f'flat{s}.npz',**lib)
        print('flat match',s,min(valid)[2] if valid else 'none',flush=True)
    b.traces=traces
    b.gold=np.load(job/'gold.npy')
    b.A=job
    b.source=b.out=out
    b.joint()
    b.quality()
    checks={}
    for k in ('flat','coverage','individual_builds','joint','recurrence','disagreements'):
        name=k+'.csv'
        target=out/name
        checks[k]=sha(target)
        if k!='disagreements':
            ref=next(x/name for x in (ROOT/'tables/boundaries',src/'checks/boundaries') if (x/name).is_file())
            require(target.read_bytes()==ref.read_bytes(),name)
    (out/'control-results.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf8')
    reference=json.loads((ROOT/'controls.json').read_bytes())
    for name,pin in reference.items():
        require(sha(out/name)==pin['sha256'],('control fingerprint mismatch',name))
    print('PASS three builds, 48 width paths, IVF-Flat, recurrence, 69 arrays and six tables.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('job',type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    run(a.source.resolve(),a.job.resolve(),a.out.resolve())
