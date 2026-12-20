"""Prepare a standalone reproduction of the eight-worker workload, separate from site runs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'study/upstream/scnet8'
ADAPTER='''
def check_node():
    import os, platform
    from pathlib import Path
    cpus=sorted(os.sched_getaffinity(0))
    if len(cpus)!=8 or platform.machine()!='x86_64' or platform.system()!='Linux':
        raise RuntimeError('Bind exactly eight physical x86-64 Linux cores')
    if 'microsoft' in platform.release().lower() or 'wsl' in platform.release().lower():
        raise RuntimeError('Use a dedicated native Linux host')
    nodes=set()
    pairs=set()
    for c in cpus:
        p=Path('/sys/devices/system/cpu')/('cpu'+str(c))
        ns=list(p.glob('node[0-9]*'))
        if len(ns)!=1:raise RuntimeError('Missing NUMA topology')
        nodes.add(ns[0].name)
        pairs.add(tuple((p/'topology'/k).read_text().strip() for k in ['physical_package_id','core_id']))
    if len(nodes)!=1 or len(pairs)!=8:raise RuntimeError('One NUMA node and 8 different cores required')
    n=nodes.pop()
    policy=[s.split(':',1)[1].strip() for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('Mems_allowed_list')]
    if not any(('bind:'+n[4:]) in line.split() for line in Path('/proc/self/numa_maps').read_text().splitlines()):
        raise RuntimeError('Use numactl to bind memory to the same NUMA node')
    return dict(job='independent-host',node=n,affinity=cpus,memory_mask=policy,
                policy=sample(cpus),measurement='independent host, same grid')
'''


def change(text, old, new, count=1):
    if text.count(old)!=count:
        raise ValueError('Unexpected upstream program: '+old)
    return text.replace(old,new)


def stage(dst):
    if dst.exists() or dst.is_relative_to(ROOT):
        raise ValueError('Use an empty new path outside the release')
    sources={}
    for n in ['bench','build_once','placement','processes','path_expand','analyze','verify','summarize']:
        text=(SITE/(n+'.py')).read_text('utf8')
        if n=='bench':
            text=change(text,"str(r/'p312')","sys.executable",2)
            text=change(text,"job=os.environ['SLURM_JOB_ID']","job='independent-host'")
        elif n=='placement':
            text=text.split('def check_node():')[0]+ADAPTER
        elif n=='summarize':
            text=change(text,"host['affinity']==end['affinity']==list(range(8))",
                        "host['affinity']==end['affinity'] and len(set(host['affinity']))==8")
            text=change(text,"cpus=list(range(8))","cpus=host['affinity']")
            text=change(text,"x['cpus']==list(range(n))","x['cpus']==host['affinity'][:n]")
            text=change(text,"set(v['governors'])=={'conservative'}",
                        "v['governors']==[host['policy']['governors'][host['affinity'].index(c)] for c in cpus]")
            text=change(text,"'separate from dedicated 16-core profile'","'independent host, original eight-worker grid'")
        compile(text,n+'.py','exec')
        sources[n+'.py']=text.encode()
    sources['menu.json']=(ROOT/'evidence/menu.json').read_bytes()
    sources['manifest.json']=(ROOT/'regenerate/upstream/scnet8/manifest.json').read_bytes()
    sources['protocol_rq3.md']=(ROOT/'service/README.md').read_bytes()
    sources['launch.py']=(ROOT/'service/launch.py').read_bytes()
    sources['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(sources.items())).encode()
    dst.mkdir(parents=True)
    for n,v in sources.items():
        (dst/n).write_bytes(v)
    print('PASS staged standalone service programs. No run started.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    stage(p.parse_args().folder.resolve())
