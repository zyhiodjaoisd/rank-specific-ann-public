"""Read-only SCNet placement checks. The first eight physical cores of node 0 are fixed."""
import os, platform, subprocess, time, re
from pathlib import Path
base=Path('/sys/devices/system')
def text(path):
    try:return path.read_text().strip()
    except OSError:return 'unavailable'
def sample(cpus):
    dirs=[base/f'cpu/cpu{c}/cpufreq' for c in cpus]
    modes=[text(f/'scaling_governor') for f in dirs]
    if os.getenv('RQ3_SCNET_NODES')=='1' and set(modes)!={'conservative'}:
        raise RuntimeError(f'Governor policy differs from SCNet probe: {modes}')
    return {'time_ns':time.monotonic_ns(),'cpus':list(cpus),'governors':modes,
            'kHz':[text(f/'scaling_cur_freq') for f in dirs]}
def snapshot(pids):
    # Use smaps on both old and recent kernels. Sum kB by mapping, with rounding per mapping.
    totals={field:0 for field in ('Pss','Rss','Private_Dirty','Shared_Dirty')}
    for pid in pids:
        counts=dict.fromkeys(totals,0)
        with open(f'/proc/{pid}/smaps',encoding='utf8',errors='replace') as fh:
            for s in fh:
                field=s.partition(':')[0]
                if field in totals:
                    totals[field]+=int(s.split()[1])
                    counts[field]+=1
        if min(counts.values())==0 or len(set(counts.values()))!=1:
            raise RuntimeError('Missing per-mapping memory counters')
    return totals
def check_node():
    assert __debug__ and platform.machine()=='x86_64' and platform.system()=='Linux'
    assert not re.search('wsl|microsoft',platform.release(),re.I)
    assert os.environ['SLURM_JOB_PARTITION']=='cdhctest' and os.environ['SLURM_JOB_ID'].isdigit()
    assert int(os.environ['SLURM_CPUS_ON_NODE'])==32 and os.environ['RQ3_SCNET_NODES']=='1'
    cpus=sorted(os.sched_getaffinity(0))
    assert cpus==list(range(8)),cpus
    pairs=set()
    for cpu in cpus:
        topology=base/f'node/node0/cpu{cpu}/topology'
        pairs.add(tuple((topology/f).read_text().strip() for f in ('physical_package_id','core_id')))
    assert len(pairs)==8
    maps=Path('/proc/self/numa_maps').read_text().splitlines()
    limits={x.split()[1] for x in maps if len(x.split())>1}
    assert 'bind:0' in limits, ('memory policy',limits)
    assert int(Path('/proc/meminfo').read_text().split()[1])>=60000000
    size=int(re.search(r'MemTotal:\s+(\d+)',(base/'node/node0/meminfo').read_text())[1])
    assert size>=12*1024*1024, size
    # Verify the task's actual inherited cgroup v1 limits, not just the machine totals.
    cg=set()
    for entry in Path('/proc/self/cgroup').read_text().splitlines():
        _,names,rel=entry.split(':',2)
        if '..' in Path(rel).parts:raise RuntimeError('invalid cgroup path')
        for name in names.split(','):
            if name not in ('cpu','memory'):continue
            parent=Path('/sys/fs/cgroup')/name
            folder=parent/rel.lstrip('/')
            while folder!=parent.parent:
                f=folder/('memory.limit_in_bytes' if name=='memory' else 'cpu.cfs_quota_us')
                if f.is_file():
                    val=int(f.read_text())
                    period=int((folder/'cpu.cfs_period_us').read_text()) if name=='cpu' else 1
                    cg.add((name,val,period))
                    assert val<0 or val>=(60*10**9 if name=='memory' else period*8)
                folder=folder.parent
    assert {k for k,_,_ in cg}=={'cpu','memory'},'need visible memory and CPU limits'
    attestation=os.environ['RQ3_ALLOCATION']
    assert 'NumCPUs=32' in attestation and 'NumNodes=1' in attestation
    assert re.search(r'\bOverSubscribe=(?:NO|EXCLUSIVE)\b',attestation)
    return dict(affinity=cpus,node=0,node_kib=size,policies=sorted(limits),job=os.environ['SLURM_JOB_ID'],
                allocation=attestation,limits=sorted(cg),memory='smaps',policy=sample(cpus))
