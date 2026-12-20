"""Prepare a portable second-host experiment from the main service inputs."""
from pathlib import Path
import hashlib, json, sys, argparse
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'checks'
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def stage(data,dest):
    if dest.exists() or dest.is_relative_to(ROOT) or dest.is_relative_to(data):
        raise ValueError('Choose a fresh path outside the artifact and data directories')
    pins=json.loads((SCRIPT/'pins.json').read_bytes())
    m=pins['service']
    for name,h in m.items():
        if sha(data/name)!=h:raise ValueError('Service input mismatch '+name)
    dest.mkdir(parents=True)
    upstream=ROOT/'study/upstream/scnet8'
    for f in ['bench.py','processes.py','path_expand.py','placement.py']:
        (dest/f).write_bytes((upstream/f).read_bytes())
    (dest/'menu.json').write_bytes((ROOT/'evidence/menu.json').read_bytes())
    (dest/'repeat.py').write_bytes((SCRIPT/'repeat.py').read_bytes())
    for name,obj in [('manifest',m),('reference',pins['reference'])]:
        (dest/(name+'.json')).write_text(json.dumps(obj,indent=2))
    (dest/'data-path.txt').write_text(str(data),encoding='utf-8')
    print('PASS seven service inputs and staged runtime',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    stage(a.data.resolve(),a.destination.resolve())
