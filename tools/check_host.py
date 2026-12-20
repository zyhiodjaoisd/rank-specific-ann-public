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
if __name__=='__main__':
    info,problems=probe()
    print(json.dumps(dict(observations=info,failed=problems,exclusive_use='requires reservation evidence'),indent=2))
    sys.exit(2 if problems else 0)
