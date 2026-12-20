#!/bin/bash
#SBATCH --job-name=rq3-check
#SBATCH --partition=cdhctest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=00:03:00
#SBATCH --output=rq3-check-%j.txt
# Standalone preflight only. From the SCNet CD home directory: sbatch scnet_probe.sh
set -u
export LC_ALL=C
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit with sbatch scnet_probe.sh from the CD cluster. Do not run on a login node."
    exit 2
fi
echo "RQ3 hardware preflight only. No benchmark or software installation."
echo "Partition=${SLURM_JOB_PARTITION:-unknown} allocated_CPUs=${SLURM_CPUS_ON_NODE:-unknown}"
if command -v scontrol >/dev/null; then
    scontrol show job -o "$SLURM_JOB_ID" 2>/dev/null | tr ' ' '\n' |
        grep -E '^(Partition|OverSubscribe|Shared|Exclusive|NumCPUs|NumNodes|TimeLimit|MinMemoryNode|MinMemoryCPU|AllocTRES)='
fi
uname -smr
getconf GNU_LIBC_VERSION
awk '/^model name/{print;exit}' /proc/cpuinfo
awk '/^(MemTotal|SwapTotal|SwapFree):/' /proc/meminfo
awk '/^(Cpus_allowed_list|Mems_allowed_list):/' /proc/self/status
df -PTk . | awk 'NR==2{print "filesystem=" $2, "available_KiB_before_user_quota=" $5}'
if type module >/dev/null 2>&1; then
    module -t avail 2>&1 | grep -Ei '^(python[^/]*/3\.12|numactl/)' | head -n 8
fi
# If the node has no usable Python, retain the topology and basic diagnostics.
interpreter=
for py in python3.12 python3; do
    if command -v "$py" >/dev/null && "$py" -I -B -c 'import sys;sys.exit(sys.version_info < (3,6))' 2>/dev/null; then
        interpreter="$py"
        break
    fi
done
if [[ -z "$interpreter" ]]; then
    echo 'REVIEW: no Python >=3.6 for the probe. The benchmark needs CPython 3.12.'
    lscpu -p=CPU,CORE,SOCKET,NODE
    echo 'Visible governors:'
    cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c
    command -v numactl >/dev/null && numactl --hardware | grep -E '^(available|node [0-9]+ cpus)'
    exit 2
fi
# Snapshot of tools/check_host.py, retaining its original eligibility rules.
"$interpreter" -I -B - <<'PY'
"""Read-only host eligibility check. Run on the candidate machine before data transfer."""
import json,os,platform,re,shutil,subprocess,sys
from pathlib import Path
def probe():
    problems=[]
    info={}
    def check(name,actual,ok):
        info[name]=actual
        if not ok:problems.append(name)
    kernel=platform.release()
    check('native_linux',kernel,sys.platform=='linux' and not re.search('microsoft|wsl',kernel,re.I))
    check('architecture',platform.machine(),platform.machine()=='x86_64')
    if sys.platform!='linux':return info,problems
    lib,ver=platform.libc_ver()
    check('libc',[lib,ver],lib=='glibc' and tuple(map(int,ver.split('.')[:2]))>=(2,28))
    py=shutil.which(os.getenv('PYTHON','python3.12'))
    check('cpython312',py,py is not None and subprocess.run([py,'-I','-B','-c',
      "import sys;sys.exit(sys.implementation.name!='cpython' or sys.version_info[:2]!=(3,12))"]).returncode==0)
    for x in ('numactl','bash','tar','sha256sum'):
        check(x,shutil.which(x),bool(shutil.which(x)))
    ram=int(re.search(r'MemTotal:\s+(\d+)',Path('/proc/meminfo').read_text())[1])
    check('RAM_KiB',ram,ram>=60000000)
    free=shutil.disk_usage('.').free
    check('free_GiB_before_copy',round(free/2**30,1),free>=40*2**30)
    for key in ['cpu.max','memory.max']:
        f=Path('/sys/fs/cgroup')/key
        if not f.exists():info[key]='inspect manually';continue
        val=f.read_text().split()
        ok=val[0]=='max' or int(val[0])>=(16*int(val[1]) if key=='cpu.max' else 60*10**9)
        check(key,val,ok)
    base=Path('/sys/devices/system')
    available=os.sched_getaffinity(0)
    good=[]
    profiles={}
    for node in sorted((base/'node').glob('node[0-9]*')):
        cores={}
        for path in sorted(node.glob('cpu[0-9]*'),key=lambda p:int(p.name[3:])):
            c=int(path.name[3:])
            if c not in available:continue
            t=path/'topology'
            pair=tuple((t/n).read_text().strip() for n in ('physical_package_id','core_id'))
            cores.setdefault(pair,c)
        picks=sorted(cores.values())[:16]
        states=[]
        for c in picks:
            f=base/f'cpu/cpu{c}/cpufreq/scaling_governor'
            states.append(f.read_text().strip() if f.is_file() else 'unavailable')
        profiles[node.name]={'physical_cores':len(cores),'selected':picks,'governors':sorted(set(states))}
        if len(picks)==16 and set(states)=={'performance'}:good.append(int(node.name[4:]))
    info['numa']=profiles
    check('eligible_NUMA_NODE',good,len(good)>0)
    return info,problems

info, problems = probe()
print('Probe interpreter', sys.version.split()[0])
for k in ('cpython312','numactl','bash','tar','sha256sum'):
    if info.get(k):
        info[k] = Path(info[k]).name
print(json.dumps(info, sort_keys=True))
# Record nested cgroup quotas alongside host totals. Do not print user paths.
root = Path('/sys/fs/cgroup')
limits = set()
for line in Path('/proc/self/cgroup').read_text().splitlines():
    _, controllers, rel = line.split(':', 2)
    if '..' in Path(rel).parts:
        continue
    if not controllers:
        mounts = [root]
    else:
        names = set(controllers.split(','))
        if not names.intersection({'cpu', 'memory'}):
            continue
        mounts = [root / controllers, root / ','.join(sorted(names))]
        mounts.extend(root / c for c in names)
    for mount in mounts:
        if not mount.is_dir():
            continue
        folder = mount / rel.lstrip('/')
        while folder != mount.parent:
            for leaf in ('cpu.max', 'memory.max', 'cpu.cfs_quota_us', 'memory.limit_in_bytes'):
                f = folder / leaf
                if not f.is_file():
                    continue
                try:
                    value = f.read_text().strip()
                    if leaf == 'cpu.cfs_quota_us':
                        value += ' ' + (folder / 'cpu.cfs_period_us').read_text().strip()
                    limits.add((leaf, value))
                    vals = value.split()
                    if vals[0] not in ('max','-1'):
                        threshold = 16 * int(vals[1]) if leaf.startswith('cpu') else 60*10**9
                        if int(vals[0]) < threshold:
                            problems.append(leaf)
                except (OSError, ValueError, IndexError):
                    problems.append(leaf + '_unknown')
            folder = folder.parent
print('Visible quotas', sorted(limits) or 'not exposed, check allocation')
usable = []
for node, profile in info.get('numa',{}).items():
    picks = profile['selected']
    if len(picks) < 16 or not info.get('numactl'):
        continue
    n = int(node[4:])
    cmd = ['numactl', '--physcpubind=' + ','.join(map(str,picks)), '--membind=' + str(n), '/bin/true']
    rc = subprocess.run(cmd).returncode
    print(node, 'CPU and memory binding exit', rc)
    if rc == 0 and n in info['eligible_NUMA_NODE']:
        usable.append(n)
if not usable:
    problems.append('binding_on_eligible_node')
print('Review Slurm exclusivity, quotas and placement again for the actual run.')
if problems:
    print('REVIEW', ', '.join(sorted(set(problems))))
    sys.exit(2)
print('CANDIDATE NUMA_NODE', usable)
PY
