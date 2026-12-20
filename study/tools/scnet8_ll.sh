#!/bin/bash
#SBATCH --job-name=scnet8-ll
#SBATCH --partition=cdhctest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --output=rq3-ll-%j.txt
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
def decode(raw):
    n,on,ran,access,miss=struct.unpack('=5Q',raw)
    if n!=2 or not on or ran<.99*on or not access or miss>access:raise RuntimeError('Unsupported group, multiplexing or inconsistent events')
    return [on,ran,access,miss]
class Cache:
    def __init__(self):
        self.fd=[]
        libc=ctypes.CDLL(None,use_errno=True)
        libc.syscall.restype=ctypes.c_long
        # PERF_TYPE_HW_CACHE, LL read access and LL read miss. VER0 attr, disabled leader.
        for r in (0,1):
            flags=(1<<5)|(1<<6)|int(r==0)
            attr=ctypes.create_string_buffer(struct.pack('=II7Q',3,64,2+(r<<16),0,0,11,flags,0,0))
            fd=libc.syscall(298,ctypes.byref(attr),0,-1,self.fd[0] if r else -1,0)
            if fd<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
            self.fd.append(fd)
    def start(self):
        fcntl.ioctl(self.fd[0],0x2403,1)
        fcntl.ioctl(self.fd[0],0x2400,1)
    def stop(self):
        fcntl.ioctl(self.fd[0],0x2401,1)
        raw=os.read(self.fd[0],40)
        for fd in self.fd:os.close(fd)
        return decode(raw)
def task(svc,name,mode,w,cpu,bar,link,out,order):
    pin(cpu)
    fn=svc.configure(name,None)
    y=np.frombuffer(out,dtype='<i4').reshape(2000,20)
    def query(i):
        v=svc.queries[i]
        ids=fn(v)
        top=expand(ids,v,2,svc.g,svc.docs)[0][:15] if mode=='full' else ()
        if i>=358:
            y[i-358,:5]=ids
            if top:y[i-358,5:5+len(top)]=top
    for i in range(cpu,358,w):query(i)
    pm=Cache()
    bar.wait(60)
    pm.start()
    for i in order[cpu::w]:query(i)
    link.send(pm.stop())
    link.close()
def run(svc,name,mode,w,rep):
    raw=ctx.RawArray(ctypes.c_int32,40000)
    y=np.frombuffer(raw,dtype='<i4').reshape(2000,20)
    y.fill(-1)
    bar=ctx.Barrier(w)
    order=np.random.default_rng(bench.menu['schedule']+rep).permutation(2000)+358
    kids=[];pipes=[]
    try:
        for cpu in range(w):
            parent,child=ctx.Pipe(False)
            p=ctx.Process(target=task,args=(svc,name,mode,w,cpu,bar,child,raw,order))
            p.start();child.close();kids.append(p);pipes.append(parent)
        for p in kids:
            p.join(90)
            if p.exitcode!=0:raise RuntimeError('worker failed or timed out')
        counters=[r.recv() for r in pipes]
    finally:
        for p in kids:
            if p.is_alive():p.terminate()
            p.join(5)
        for pipe in pipes:pipe.close()
    full=int(mode=='full')
    h=hashlib.sha256(y[:,:20 if full else 5].tobytes()).hexdigest()
    assert h==expected[name][full]
    a=sum(c[2] for c in counters);m=sum(c[3] for c in counters)
    return dict(name=name,mode=mode,workers=w,rep=rep,n=2000,ids=h,counters=counters,access=a,miss=m,per_request=m/2000,rate=m/a)
assert os.uname().machine=='x86_64'
assert __debug__
record=check_node()
print(record)
print(next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')))
try:
    x=bytearray(32*1024*1024)
    probe=Cache();probe.start()
    for i in range(0,len(x),64):x[i]+=1
    p=probe.stop();print('LL_PROBE',p)
    if not p[-1]:raise RuntimeError('probe reports zero misses')
    del x
except (OSError,RuntimeError,struct.error) as err:
    print('LL_UNAVAILABLE',repr(err))
    raise SystemExit(3)
for name in ['11_E.index','11_P.index','11_order.npy','docs.npy','fp32_q.npy','offsets.npy','neighbors.i32']:
    assert bench.digest(bench.file(name))==bench.read(Path('manifest.json'))[name]
assert len(os.listdir('/proc/self/task'))==1
data=[]
# Load both once outside all counting windows. Alternate order to reduce drift.
services={k:bench.Service(11,k[0]) for k in expected}
for rep in range(4):
    for name in list(expected)[::1 if rep%2==0 else -1]:
        for mode in ['search','full'][::1 if rep<2 else -1]:
            for w in [1,8][::1 if rep%2==0 else -1]:
                assert len(os.listdir('/proc/self/task'))==1
                row=run(services[name],name,mode,w,rep)
                print('LL_ROW',json.dumps(row))
                data.append(row)
assert len(data)==32
check_node()
dest=Path.home()/('scnet8-ll-'+os.environ['SLURM_JOB_ID']+'.json')
with dest.open('x') as f:json.dump(dict(placement=record,rows=data),f)
print('LL_COMPLETE',bench.digest(dest))
PYTHON
