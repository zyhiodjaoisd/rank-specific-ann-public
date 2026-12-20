"""Produce a self-contained tar for the dedicated Linux host, plus a small tools-only ZIP."""
from pathlib import Path
import io,json,tarfile,hashlib,zipfile,shutil,sys
root=Path(__file__).resolve().parent
def read(n):return json.loads((root/n).read_text(encoding='utf-8-sig'))
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
names=['README.md','run.sh','setup_offline.py','bench.py','analyze.py','figures.py','verify.py','report.py','host_setup.py','processes.py','build_once.py','smoke.py','path_expand.py','menu.json','protocol_rq3.md','manifest.json','wheels.json']
wheel=read('wheels.json')
tools={k:root/k for k in names}
for n,h in wheel.items():
    f=root/'wheels'/n
    assert sha(f)==h
    tools['wheels/'+n]=f
def norm(k,f):
    return f.read_bytes() if k.endswith('.whl') else f.read_text(encoding='utf-8-sig').encode('utf8')
def checksum(f):
    h=sha(f)
    f.with_suffix(f.suffix+'.sha256').write_bytes((h+'  '+f.name+'\n').encode('ascii'))
    print(f.name,f.stat().st_size,h,flush=True)
with zipfile.ZipFile(root/'rq3-tools.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for k,f in tools.items():z.writestr(k,f.read_bytes())
checksum(root/'rq3-tools.zip')
if '--tools-only' in sys.argv:sys.exit()
local=read('local_paths.json');manifest=read('manifest.json')
payload={'data/'+k:(root/local[k] if k in local else root/'data'/k) for k in manifest}
target=root/'rq3-server.tar'
assert not target.exists() and shutil.disk_usage(root).free>sum(f.stat().st_size for f in payload.values())+5*1024**3
tmp=target.with_suffix('.partial')
files={**tools,**payload}
expected={}
with tarfile.open(tmp,'w',format=tarfile.PAX_FORMAT) as ar:
    for k,f in files.items():
        member=tarfile.TarInfo('rq3-server/'+k);member.size=f.stat().st_size;member.mode=0o755 if k=='run.sh' else 0o644
        with f.open('rb') as data:ar.addfile(member,data)
        expected[member.name]=manifest[k[5:]] if k.startswith('data/') else sha(f)
        if member.size>10**9:print('added',k,flush=True)
with tarfile.open(tmp,'r') as ar:
    for member in ar:
        h=hashlib.file_digest(ar.extractfile(member),'sha256').hexdigest()
        assert h==expected.pop(member.name),member.name
assert not expected
tmp.replace(target);checksum(target)
print('PASS',len(files),'members')

