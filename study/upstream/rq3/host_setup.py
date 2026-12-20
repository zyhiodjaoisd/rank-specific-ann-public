"""Select one CPU per core on a single NUMA node. Never changes the local pilot host."""
import json,os,sys,shutil,platform,subprocess,signal
from pathlib import Path
from contextlib import contextmanager
def cpulist(xs):
    ans=set()
    for spec in xs.strip().split(','):
        a,*b=map(int,spec.split('-'))
        ans.update(range(a,(b[0] if b else a)+1))
    return ans
def plan(base,allowed,want=None):
    nodes=[]
    for folder in (base/'node').glob('node[0-9]*'):
        no=int(folder.name[4:])
        if want is not None and int(want)!=no:continue
        avail=sorted(cpulist((folder/'cpulist').read_text())&allowed)
        cores={}
        for cpu in avail:
            d=base/'cpu'/f'cpu{cpu}'/'topology'
            ids=tuple((d/k).read_text().strip() for k in ('physical_package_id','core_id'))
            cores.setdefault(ids,cpu)
        if len(cores)>=16:
            nodes.append((no,sorted(cores.values())[:16]))
    if not nodes:raise RuntimeError('No eligible NUMA node with at least 16 accessible physical cores')
    return min(nodes)
@contextmanager
def governor(files,allow_write,out):
    original={f:f.read_text().strip() for f in files}
    changed=[]
    if any(g!='performance' for g in original.values()) and not allow_write:
        raise RuntimeError('Performance policy not active. Use a dedicated reservation with RQ3_TEMP_PERFORMANCE=yes only if authorized to change governors.')
    out.write_text(json.dumps({str(f):g for f,g in original.items()},indent=2))
    try:
        for f,old in original.items():
            if old!='performance':
                changed.append(f);f.write_text('performance\n')
            if f.read_text().strip()!='performance':raise RuntimeError(str(f))
        yield
    finally:
        failed=[]
        for f in reversed(changed):
            try:f.write_text(original[f]+'\n')
            except OSError as exc:failed.append(str(exc))
        if failed:raise RuntimeError('Restore failed: '+str(failed))
def serve(out):
    if os.getenv('RQ3_EXCLUSIVE')!='yes' or 'microsoft' in platform.release().lower() or 'wsl' in platform.release().lower():
        raise RuntimeError('Requires a reserved, dedicated native Linux machine')
    if not shutil.which('numactl'):raise RuntimeError('numactl is required for explicit RAM placement')
    total=int(Path('/proc/meminfo').read_text().split()[1])
    if total<60000000:raise RuntimeError('Requires a host with 64 GB RAM or more')
    base=Path('/sys/devices/system')
    node,cpu=plan(base,set(os.sched_getaffinity(0)),os.getenv('NUMA_NODE'))
    files=sorted({(base/'cpu'/f'cpu{c}/cpufreq/scaling_governor').resolve(strict=True) for c in cpu})
    prefix=['numactl','--physcpubind='+','.join(map(str,cpu)),f'--membind={node}']
    dst=Path(out).resolve();dst.mkdir(exist_ok=True,parents=True)
    cmd=prefix+[sys.executable,'-B','-u','bench.py','server',str(dst)]
    print('server placement',cmd,flush=True)
    def interrupted(*args):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted)
    with governor(files,os.getenv('RQ3_TEMP_PERFORMANCE')=='yes',dst/'governors_before.json'):
        subprocess.run(cmd,check=True)
    save={str(f):f.read_text().strip() for f in files}
    (dst/'governors_after.json').write_text(json.dumps(save,indent=2))
    assert save==json.loads((dst/'governors_before.json').read_text())
def test():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as d:
        base=Path(d)
        (base/'node/node0').mkdir(parents=True)
        (base/'node/node0/cpulist').write_text('0-15,16-31')
        for c in range(32):
            path=base/f'cpu/cpu{c}/topology';path.mkdir(parents=True)
            (path/'physical_package_id').write_text('0')
            (path/'core_id').write_text(str(c//2))
        assert plan(base,set(range(32)))==(0,list(range(0,32,2)))
        f=base/'fake_governor';f.write_text('powersave\n')
        try:
            with governor([f],True,base/'before'):
                assert f.read_text().strip()=='performance'
                raise KeyboardInterrupt()
        except KeyboardInterrupt:pass
        assert f.read_text().strip()=='powersave'
    print('PASS placement and rollback on temporary fixtures')
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:serve(sys.argv[1])

