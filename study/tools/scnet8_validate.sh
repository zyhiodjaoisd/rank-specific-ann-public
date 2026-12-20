#!/bin/bash
#SBATCH --job-name=scnet8-validate
#SBATCH --partition=cdhctest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=rq3-validate-%j.txt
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
def probe(kind):
    rows=[]
    for repeat in range(2):
        for size in (32768,33554432):
            x=bytearray(size)
            p=Group(kind)
            try:
                p.start()
                for j in range(33554432//size):
                    for i in range(0,len(x),64):x[i]^=1
                v=p.stop()
            finally:p.close()
            bad=issues(kind,v)
            # No misses on a hot working set can be legitimate.
            if size==32768 and 'zero_miss' in bad:bad.remove('zero_miss')
            rows.append([size,v,bad])
            print(kind+'_RAW',size,v,bad)
    return rows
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
    pm=Group(event)
    bar.wait(60)
    pm.start()
    for i in order[cpu::w]:query(i)
    c=pm.stop()
    if issues(event,c):raise RuntimeError((event,c,issues(event,c)))
    link.send(c)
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
    return [name,mode,w,rep,h,counters]
assert os.uname().machine=='x86_64'
assert __debug__
record=check_node()
print(record)
print(next(x.strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')))
# A completed diagnostic with no usable event is distinct from a benchmark.
diagnosis={}
ok=[]
for k in ('LL','CORE'):
    try:
        vals=probe(k)
        valid=not any(v[-1] for v in vals)
        if k=='LL' and any(vals[i+1][1][-1]<=vals[i][1][-1] for i in (0,2)):valid=False
        diagnosis[k]={'probes':vals,'valid':valid}
        if valid:ok.append(k)
    except (OSError,struct.error) as err:
        diagnosis[k]={'error':repr(err),'valid':False}
    print(k+'_CHECK',diagnosis[k]['valid'])
event=ok[0] if ok else None
def save(rows):
    dest=Path.home()/('scnet8-validate-'+os.environ['SLURM_JOB_ID']+'.txt')
    obj=dict(placement=record,kernel=os.uname().release,diagnosis=diagnosis,event=event,rows=rows)
    with dest.open('x') as f:
        json.dump(obj,f,separators=(',',':'))
        f.write('\n')
    print('DIAGNOSTIC_COMPLETE',event or 'PROBE_ONLY',len(rows),bench.digest(dest))
if not event:
    save([])
    raise SystemExit(0)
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
                print(event+'_WINDOW',*row[:4],sum(z[3] for z in row[5]),sum(z[4] for z in row[5]))
                data.append(row)
assert len(data)==32
check_node()
save(data)
PYTHON
