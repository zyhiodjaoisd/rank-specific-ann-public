"""One address space per CPU slot. Faiss searches and title expansion are unchanged."""
import os,hashlib,resource,time,ctypes,multiprocessing as mp
import numpy as np,faiss
from pathlib import Path
from path_expand import expand
from time import perf_counter_ns as now
ctx=mp.get_context('fork')
class OriginalRows:
    def __init__(self,base,inverse):
        self.base,self.inverse=base,inverse
    def __getitem__(self,ids):return self.base[self.inverse[ids]]
def single_store(ix,order,path,expected):
    if set(ix)=={'P'}:
        x=np.load(path)
        assert x.dtype==np.float32 and x.shape==(1000000,384)
        x.flags.writeable=False
        return x,dict(source='external',zero_copy=False,vector_bytes=x.nbytes)
    flat=ix['F'] if 'F' in ix else faiss.downcast_index(next(v for k,v in ix.items() if k!='P').storage)
    raw=flat.get_xb()
    x=faiss.rev_swig_ptr(raw,flat.ntotal*flat.d).reshape(flat.ntotal,flat.d)
    assert x.dtype==np.float32 and x.ctypes.data==int(raw) and not x.flags.owndata
    x.flags.writeable=False
    if order is not None:
        assert order.dtype==np.int32
        inv=np.empty_like(order);inv[order]=np.arange(len(order),dtype=np.int32)
        assert np.array_equal(order[inv],np.arange(len(order)))
        inv.flags.writeable=order.flags.writeable=False
        db=OriginalRows(x,inv)
    else:db=x
    # Hash every row in original order and the original npy header. No second matrix is read.
    with path.open('rb') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,fort,dt=np.lib.format.read_array_header_1_0(f)
        assert shape==x.shape and not fort and dt==x.dtype
        n=f.tell();f.seek(0);h=hashlib.sha256(f.read(n))
    for i in range(0,len(x),1024):h.update(db[i:i+1024])
    assert h.hexdigest()==expected
    return db,dict(source='Faiss Flat storage',zero_copy=True,vector_bytes=x.nbytes,original_sha256=h.hexdigest(),nrows=len(x))
def snapshot(pids):
    totals={field:0 for field in ('Pss','Rss','Private_Dirty','Shared_Dirty')}
    for pid in pids:
        info=Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines()
        vals={s.split(':')[0]:int(s.split()[1]) for s in info if s.split(':')[0] in totals}
        assert set(vals)==set(totals)
        for k,v in vals.items():totals[k]+=v
    return totals
def info():
    u=resource.getrusage(resource.RUSAGE_SELF)
    return (u.ru_majflt,u.ru_minflt,u.ru_utime,u.ru_stime,u.ru_maxrss)
def pin(cpu):
    os.sched_setaffinity(0,{cpu});faiss.omp_set_num_threads(1)
    assert os.sched_getaffinity(0)=={cpu} and faiss.omp_get_max_threads()==1
def branch(cpu,svc,name,pipe):
    pin(cpu)
    pq=svc.configure(name.split('_')[-1],None)
    pipe.send(info())
    v=np.empty(384,np.float32)
    while True:
        n=pipe.recv_bytes_into(v)
        if n==0:return
        if n==1:pipe.send(info());continue
        assert n==v.nbytes
        pipe.send_bytes(np.asarray(pq(v),dtype='<i8'))
def lane(cpu,svc,name,i,lanes,control,aux,raw):
    pin(cpu)
    data=np.frombuffer(raw,dtype=np.int64).reshape(-1,25)
    fn=svc.configure(name,aux)
    def usage():
        total=[info()]
        if aux is not None:
            aux.send_bytes(b'?');total.append(aux.recv())
        return total
    if aux is not None:aux.recv()
    control.send(usage())
    while True:
        cmd=control.recv()
        if cmd=='stop':
            if aux is not None:aux.send_bytes(b'')
            return
        start,end=cmd
        for j in range(start+i,end,lanes):
            v=svc.queries[data[j,0]]
            t0=now();ids=fn(v);t1=now()
            final=expand(ids,v,2,svc.g,svc.docs)[0][:15]
            t2=now()
            data[j,1:5]=t0,t1,t2,i
            data[j,5:10]=ids
            data[j,10:10+len(final)]=final
        control.send(usage())
def measure(svc,cpus,mode,name,cal,test):
    assert len(os.listdir('/proc/self/task'))==1,'Do not fork after starting native threads'
    lanes=len(cpus) if mode=='serial' else len(cpus)//2
    assert len(cal)==358 and len(test)==2000
    raw=ctx.RawArray(ctypes.c_int64,25*(2358+358))
    data=np.frombuffer(raw,dtype=np.int64).reshape(-1,25)
    data.fill(-1);data[:,0]=np.r_[cal,test,np.arange(358)]
    procs=[];controls=[];handles=[]
    def start(target,*args):
        p=ctx.Process(target=target,args=args,daemon=True);p.start();procs.append(p)
    def collect(command=None):
        if command:
            for pipe in controls:pipe.send(command)
        values=[]
        for pipe in controls:
            limit=time.monotonic()+1800
            while not pipe.poll(.3):
                if time.monotonic()>limit or any(p.exitcode is not None for p in procs):
                    raise RuntimeError('fork worker terminated or timed out')
            values+=pipe.recv()
        assert len(values)==len(cpus)
        return np.asarray(values)
    try:
        for i in range(lanes):
            aux=None
            if mode=='split':
                aux,b=ctx.Pipe();handles.extend([aux,b])
                start(branch,cpus[i+lanes],svc,name,b)
            parent,child=ctx.Pipe();controls.append(parent);handles.extend([parent,child])
            start(lane,cpus[i],svc,name,i,lanes,child,aux,raw)
        before=collect()
        pids=[os.getpid()]+[p.pid for p in procs]
        snap0=snapshot(pids)
        if name!='Flat':before=collect((2358,2716))
        snap1=snapshot(pids)
        collect((0,358));after=collect((358,2358))
        snap2=snapshot(pids)
        for pipe in controls:pipe.send('stop')
        for p in procs:
            p.join(30)
            if p.exitcode!=0:raise RuntimeError(f'failed child {p.pid} {p.exitcode}')
        dif=(after-before).sum(0)
        snap=[snap0,snap1,snap2]
        stats=dict(processes=len(cpus),lanes=lanes,major=int(dif[0]),minor=int(dif[1]),user_s=float(dif[2]),sys_s=float(dif[3]),
                   peak_kib=int(after[:,4].max()),pss_kib=max(z['Pss'] for z in snap),
                   private_growth_kib=snap2['Private_Dirty']-snap1['Private_Dirty'],snapshots=snap)
        assert np.all(data[:2358,5:10]>=0)
        return data[:2358].copy(),stats
    finally:
        for p in procs:
            if p.is_alive():p.terminate()
            p.join(10)
        for h in handles:h.close()

