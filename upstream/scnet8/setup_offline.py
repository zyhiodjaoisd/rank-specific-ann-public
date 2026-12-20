"""Install pinned Linux wheels in-place without pip, root access or network."""
from pathlib import Path
import platform, sys, hashlib, json, zipfile
r=Path(__file__).resolve().parent
assert __debug__ and sys.version_info[:2]==(3,12) and platform.machine()=='x86_64' and sys.platform=='linux'
assert platform.libc_ver()[0]=='glibc' and tuple(map(int,platform.libc_ver()[1].split('.')[:2]))>=(2,28)
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
w=json.loads((r/'wheels.json').read_text(encoding='utf-8-sig'))
for n,h in w.items():
    f=r/'wheels'/n
    assert sha(f)==h,f.name
dest=r/'linux_deps'
dest.mkdir(exist_ok=True)
marker=dest/'installed.json'
if not marker.exists() or json.loads(marker.read_text())!=w:
    for n in w:
        with zipfile.ZipFile(r/'wheels'/n) as z:
            for k in z.namelist():
                assert not Path(k).is_absolute() and '..' not in Path(k).parts
            z.extractall(dest)
    marker.write_text(json.dumps(w))
print('Verified',len(w),'wheels',sys.version.split()[0])

