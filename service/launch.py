"""Run in an explicitly allocated environment. Default mode only checks runtime and settings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

root=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measure',action='store_true')
    a=p.parse_args()
    if not __debug__ or platform.system()!='Linux' or sys.version_info[:2]!=(3,12):
        raise RuntimeError('Use CPython 3.12 on Linux without optimization flags')
    if (root/'local_paths.json').exists() or os.getenv('RQ3_SCNET_NODES'):
        raise RuntimeError('Use an independent workspace and the default data directory')
    for line in (root/'SHA256SUMS').read_text('ascii').splitlines():
        h,n=line.split('  ')
        if hashlib.sha256((root/n).read_bytes()).hexdigest()!=h:
            raise ValueError(n)
    import bench
    if len(json.loads((root/'manifest.json').read_bytes()))!=28:
        raise ValueError('Expected 28 input files')
    if bench.faiss.__version__!='1.16.0' or bench.np.__version__!='2.4.6':
        raise ValueError('Check runtime versions')
    print('PASS runtime',bench.faiss.__version__,bench.np.__version__,{s:len(bench.groups(s)) for s in (11,23,37)})
    if not a.measure:return
    from placement import check_node
    check_node()
    out=root/'independent-results'
    out.mkdir(exist_ok=False)
    for name in ['bench','analyze','verify','summarize']:
        args=['scnet8'] if name=='bench' else []
        subprocess.run([sys.executable,'-B','-u',str(root/(name+'.py')),*args,str(out)],check=True,cwd=root)
    print('PASS independent-host measurement. Keep the host and drift reports with the new results.')


if __name__=='__main__':main()
