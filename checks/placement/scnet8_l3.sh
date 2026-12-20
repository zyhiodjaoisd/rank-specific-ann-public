#!/bin/bash
#SBATCH --job-name=scnet8-l3
#SBATCH --partition=cdhctest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=00:12:00
#SBATCH --output=rq3-l3-%j.txt
set -euo pipefail
umask 077
export LC_ALL=C
: "${SLURM_JOB_ID:?Submit only on an allocated SCNet compute node}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ && "${SLURM_JOB_PARTITION:-}" == cdhctest && "${SLURM_CPUS_ON_NODE:-}" == 32 ]]
cd "$HOME/scnet8-check-190436/scnet8"
[[ -s runs/scnet8-190579/summary/verified.json && -d data && ! -f local_paths.json ]]
export RQ3_SCNET_NODES="${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}"
RQ3_ALLOCATION=$(scontrol show job -o "$SLURM_JOB_ID" | tr ' ' '\n' | grep -E '^(NumNodes|NumCPUs|OverSubscribe|Partition|TimeLimit|AllocTRES)=' | tr '\n' ' ')
export RQ3_ALLOCATION
[[ "$RQ3_SCNET_NODES" = 1 && "$RQ3_ALLOCATION" =~ OverSubscribe=(NO|EXCLUSIVE)[[:space:]] ]]
printf '%s  SHA256SUMS\n' 'f61ab98c36bd33f53fa01b3d1ef09f7f99d90d357bc85f5befb4eb5f55e42ef4' | sha256sum -c -
sha256sum -c --quiet SHA256SUMS
uname -r
head -n 1 /proc/sys/kernel/perf_event_paranoid || true
numactl --physcpubind=0-7 --membind=0 ./p312 -u - <<'PYTHON'
# Linux x86-64 perf_event_open grouped per current worker, userspace only.
import ctypes,os,fcntl,struct,json,time,hashlib,platform
from pathlib import Path
import bench
from processes import pin,ctx
import numpy as np
from placement import check_node
from path_expand import expand
expected={'E256':['a5df176d9accc06d59bde26cc7a581524383e1943fc6cf350988f4999186b707','c8aa78631900582db32b3f5c06a59e8e60af123332a9c72b18c0ec558b8b92a8'],
          'P48x200':['85983cfada3cc0d2f2443539acffa45c4cf2b053fbfe738f6f011b7717e459fd','81da7d1ddf263fcc5af0a86218a7c17065a3e039824145caef05736319816083']}
def issues(kind,values):
    n,on,ran,a,b=values
    bad=[]
    if n!=2:bad.append('group_size')
    if not on:bad.append('no_enabled_time')
    if ran*100<99*on or ran>on:bad.append('scheduling')
    if not a:bad.append('zero_'+('access' if kind=='LL' else 'cycles'))
    if not b:bad.append('zero_'+('miss' if kind=='LL' else 'instructions'))
    if kind=='LL' and b>a:bad.append('miss_gt_access')
    return bad
class Group:
    def __init__(self,kind):
        self.fd=[]
        libc=ctypes.CDLL(None,use_errno=True)
        libc.syscall.restype=ctypes.c_long
        # Only standard group events on the calling thread. Exclude kernel and hypervisor.
        for r in (0,1):
            flags=(1<<5)|(1<<6)|int(r==0)
            ty,config=(3,2+(r<<16)) if kind=='LL' else (0,r)
            attr=ctypes.create_string_buffer(struct.pack('=II7Q',ty,64,config,0,0,11,flags,0,0))
            fd=libc.syscall(298,ctypes.byref(attr),0,-1,self.fd[0] if r else -1,0)
            if fd<0:
                err=ctypes.get_errno()
                self.close()
                raise OSError(err,os.strerror(err))
            self.fd.append(fd)
    def close(self):
        while self.fd:os.close(self.fd.pop())
    def start(self):
        fcntl.ioctl(self.fd[0],0x2403,1)
        fcntl.ioctl(self.fd[0],0x2400,1)
    def stop(self):
        try:
            fcntl.ioctl(self.fd[0],0x2401,1)
            return list(struct.unpack('=5Q',os.read(self.fd[0],40)))
        finally:self.close()

import resource,zipfile,io
from time import perf_counter_ns as clock
from placement import sample
def cpulist(s):
    cpus=set()
    for term in s.strip().split(','):
        ends=list(map(int,term.split('-')))
        if not 1<=len(ends)<=2 or not 0<=ends[0]<=ends[-1]<4096:raise ValueError(term)
        cpus.update(range(ends[0],ends[-1]+1))
    return sorted(cpus)
def discover(root):
    topo=[]
    for cpu in range(8):
        hits=[]
        for k in sorted((root/f'cpu{cpu}/cache').glob('index*')):
            def get(field):
                try:return (k/field).read_text().strip()
                except OSError:return ''
            if get('level')!='3' or get('type')!='Unified':continue
            listing,mask=get('shared_cpu_list'),get('shared_cpu_map')
            g=cpulist(listing) if listing else []
            if mask:
                bits=int(mask.replace(',',''),16)
                ids=[j for j in range(bits.bit_length()) if bits>>j&1]
                if listing and ids!=g:raise ValueError('list/map mismatch')
                g=ids
            hits.append([cpu,g,get('size'),listing,mask])
        if len(hits)!=1:raise ValueError(('L3 descriptors',cpu,hits))
        topo.append(hits[0])
    return topo
def topology(topo):
    groups=sorted({tuple(t[1]) for t in topo})
    if ([x[0] for x in topo]!=list(range(8)) or len(groups)!=2 or
        not all(len(g)==4 for g in groups) or sorted(sum(groups,()))!=list(range(8)) or
        not all(x[0] in x[1] for x in topo) or len({x[2] for x in topo})!=1):
        raise ValueError('need two symmetric, disjoint four-core L3 groups on node 0')
    return groups
def layouts(groups,rep):
    # The physical CPU assigned each query is identical across the two complementary pairs.
    a,b=[g[rep:]+g[:rep] for g in groups]
    return [a,b,a[:2]+b[2:],b[:2]+a[2:]]
def schedule():
    # A balanced Latin square. Each placement occupies each position once.
    square=((0,2,3,1),(2,1,0,3),(1,3,2,0),(3,0,1,2))
    for rep in range(4):
        for arm in square[rep]:
            for idx in square[(rep+arm)%4]:
                yield rep,arm,idx
def worker(svc,name,full,lane,cpu,bar,link,raw,tm,order):
    pin(cpu)
    fn=svc.configure(name,None)
    ids=np.frombuffer(raw,dtype='<i4').reshape(4,500,20)[lane]
    duration=np.frombuffer(tm,dtype='<i8').reshape(4,500)[lane]
    def query(i):
        v=svc.queries[i]
        first=fn(v)
        tail=expand(first,v,2,svc.g,svc.docs)[0][:15] if full else ()
        return first,tail
    # Each work queue is warmed for the same 358 questions across placements.
    for i in range(lane,358,4):query(i)
    assert os.sched_getaffinity(0)=={cpu} and len(os.listdir('/proc/self/task'))==1
    pm=Group('CORE')
    seq=order[lane::4]
    before=resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    bar.wait(60)
    pm.start()
    begin=clock()
    for j,i in enumerate(seq):
        start=clock()
        first,tail=query(i)
        duration[j]=clock()-start
        ids[j,:5]=first
        if full:ids[j,5:5+len(tail)]=tail
    end=clock()
    counts=pm.stop()
    after=resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    assert os.sched_getaffinity(0)=={cpu}
    link.send([cpu,begin,end,after-before,counts])
    link.close()
def run(svc,name,full,cores,order):
    raw=ctx.RawArray(ctypes.c_int32,40000)
    tm=ctx.RawArray(ctypes.c_int64,2000)
    y=np.frombuffer(raw,dtype='<i4').reshape(4,500,20)
    y.fill(-1)
    bar=ctx.Barrier(4)
    kids=[];pipes=[]
    try:
        for lane,cpu in enumerate(cores):
            p,c=ctx.Pipe(False)
            child=ctx.Process(target=worker,args=(svc,name,full,lane,cpu,bar,c,raw,tm,order))
            child.start();c.close();kids.append(child);pipes.append(p)
        for child in kids:
            child.join(90)
            if child.exitcode!=0:raise RuntimeError('worker failed or timed out')
        info=[p.recv() for p in pipes]
    finally:
        for child in kids:
            if child.is_alive():child.terminate()
            child.join(5)
        for p in pipes:p.close()
    assert [z[0] for z in info]==list(cores)
    ix=order.reshape(500,4).T.flatten()-358
    inv=np.argsort(ix)
    h=hashlib.sha256(y.reshape(2000,20)[inv,:20 if full else 5].tobytes()).hexdigest()
    assert h==expected[name][int(full)],(name,full,h)
    ns=np.frombuffer(tm,dtype='<i8')[inv]
    assert len(ns)==2000 and ns.min()>0
    return info,h,ns
def stats(info,ns):
    if any(x[3] or issues('CORE',x[4]) for x in info):
        raise RuntimeError(('major fault or rejected group',info))
    c,i,t=[sum(x[4][j] for x in info) for j in (3,4,1)]
    span=max(x[2] for x in info)-min(x[1] for x in info)
    return [c,i,t,int(ns.sum()),int(np.partition(ns,1899)[1899]),span]
def emit(body):
    with receipt.open('x',encoding='ascii') as f:f.write(body)
    print('PLACEMENT_RECEIPT',bench.digest(receipt),receipt.stat().st_size)
assert os.uname().machine=='x86_64' and __debug__
pre=check_node()
job=os.environ['SLURM_JOB_ID']
base=Path.home()/('scnet8-l3-'+job)
receipt=base.with_suffix('.txt')
cpuinfo=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
print('MODEL',cpuinfo)
try:
    topo=discover(Path('/sys/devices/system/cpu'))
    print('SYSFS',topo)
    groups=topology(topo)
    if 'Hygon C86 7285' not in cpuinfo:raise ValueError(cpuinfo)
except (ValueError,OSError) as err:
    print('NO_MATCH',repr(err))
    emit('NO_MATCH '+job+' '+repr(err)+'\n'+repr(locals().get('topo',[]))+'\n')
    raise SystemExit(0)
print('L3_GROUPS',groups)
for name in ['11_E.index','11_P.index','11_order.npy','docs.npy','fp32_q.npy','offsets.npy','neighbors.i32']:
    assert bench.digest(bench.file(name))==bench.read(Path('manifest.json'))[name]
assert len(os.listdir('/proc/self/task'))==1
services={k:bench.Service(11,k[0]) for k in expected}
seed=bench.menu['schedule']
arms=[('E256',False),('P48x200',False),('E256',True),('P48x200',True)]
rawrows=[]; receipts={}; latency=[]
for rep,arm,idx in schedule():
    name,full=arms[arm]
    cpus=layouts(groups,rep)[idx]
    order=np.random.default_rng(seed+rep).permutation(2000)+358
    assert len(os.listdir('/proc/self/task'))==1
    preclock=sample(range(8))
    info,h,ns=run(services[name],name,full,cpus,order)
    postclock=sample(range(8))
    rawrows.append([rep,arm,idx,info,h,preclock,postclock])
    latency.append(ns)
    v=stats(info,ns)
    receipts[rep,arm,idx]=v
    print('L3_WINDOW',len(rawrows),rep,arm,idx,*v)
assert len(receipts)==64 and topology(discover(Path('/sys/devices/system/cpu')))==groups
post=check_node()
meta=dict(job=job,pre=pre,post=post,seed=seed,model=cpuinfo,topo=topo,kernel=os.uname().release,rows=rawrows)
archive=base.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    z.writestr('run.json',json.dumps(meta,separators=(',',':')))
    buf=io.BytesIO()
    np.save(buf,np.stack(latency),allow_pickle=False)
    z.writestr('latency.npy',buf.getvalue())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    back=json.loads(z.read('run.json'))
    times=np.load(io.BytesIO(z.read('latency.npy')),allow_pickle=False)
    for row,vec in zip(back['rows'],times,strict=True):
        assert receipts[tuple(row[:3])]==stats(row[3],vec)
digest=bench.digest(archive)
print('L3_ARCHIVE',digest,archive.stat().st_size)
header=' '.join(['L3v1',job,topo[0][2],*[''.join(map(str,g)) for g in groups],str(seed),digest])
emit(header+'\n'+''.join(' '.join(map(str,receipts[k]))+'\n' for k in sorted(receipts)))
print('L3_COMPLETE',len(rawrows),times.size)
PYTHON
