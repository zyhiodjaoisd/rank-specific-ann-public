"""Recreate the eight-core compatibility harness with no private runtime or corpus."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT/'service-lock.json').read_bytes())
REF = {n:h for h,n in (s.split('  ', 1) for s in LOCK['manifest'].splitlines())}
EXTRA = LOCK['inputs']
PY = 'python3.12'
WHEELS = json.loads(EXTRA['wheels.json'])
FILES = [n for n in REF if '/' not in n and n not in EXTRA]

def need(ok, message):
    if not ok:
        raise ValueError(message)

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check():
    need(__debug__ and len(REF)==len(LOCK['manifest'].splitlines())==125, 'enable assertions and check lock')
    need(digest(LOCK['manifest'].encode())==LOCK['manifest_sha256'], 'reference manifest')
    for n in REF:
        p=PurePosixPath(n)
        need(not p.is_absolute() and n==p.as_posix() and '..' not in p.parts and '\\' not in n and ':' not in n, n)
    need(len(EXTRA)==5 and len(FILES)==16 and len(WHEELS)==13, 'service inputs')
    for n,txt in EXTRA.items():
        need(digest(txt.encode())==REF[n], n)
    for n,h in WHEELS.items():
        need(REF['wheels/'+n]==h and Path(n).name==n and n.endswith('.whl'), n)
    with zipfile.ZipFile(ROOT/'rank-specific-ann-source.zip') as src:
        for n in FILES:
            need(digest(src.read('upstream/scnet8/'+n))==REF[n], n)
    print('PASS service recipe, 16 source files, 5 text inputs, 13 wheel pins and 125 reference digests',flush=True)

def cache(folder, index_only=False):
    from urllib.request import urlopen
    from urllib.parse import urlsplit
    def trusted(url):
        uri=urlsplit(url)
        need(uri.scheme=='https' and uri.hostname=='files.pythonhosted.org', 'wheel URL')
    if not index_only:
        folder.mkdir(parents=True,exist_ok=True)
    failures=[]
    for n,h in WHEELS.items():
        try:
            f=folder/n if folder else None
            if not index_only and f.exists():
                need(sha(f)==h,n)
                continue
            pkg,version=n.split('-')[:2]
            with urlopen(f'https://pypi.org/pypi/{pkg}/{version}/json', timeout=20) as reply:
                files=json.load(reply)['urls']
            item,=[x for x in files if x['filename']==n and x['digests']['sha256']==h and not x['yanked']]
            trusted(item['url'])
            if not index_only:
                with urlopen(item['url'], timeout=90) as reply:
                    trusted(reply.geturl())
                    data=reply.read(item['size']+1)
                need(len(data)==item['size'] and digest(data)==h,n)
                with f.open('xb') as out:
                    out.write(data)
            print('MATCH',pkg,version,flush=True)
        except Exception as e:
            print('UNVERIFIED',n,type(e).__name__,str(e)[:120],flush=True)
            failures.append(n)
    need(not failures,'Unverified wheel count '+str(len(failures)))
    print('PASS 13 wheel metadata matches' if index_only else 'PASS 13 verified local wheels')

def write(dst, blob):
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open('xb') as out:
        out.write(blob)

def runtime(out):
    base=Path('/usr/lib/python3.12')
    pkgs=[s.split()[0].split(':')[0] for s in EXTRA['versions.txt'].splitlines()]
    owned=subprocess.check_output(['dpkg-query','-L','python3.12-minimal',
        'libpython3.12-minimal','libpython3.12-stdlib'], text=True).splitlines()
    versions=subprocess.check_output(['dpkg-query','-W',r'-f=${binary:Package} ${Version}\n',*pkgs],text=True)
    write(out/'versions.txt',versions.encode())
    pack=out/'rt/lib/python312.zip'
    pack.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(pack,'x') as z:
        for p in sorted(set(map(Path,owned))):
            if not p.is_relative_to(base) or p.is_symlink() or not p.is_file():
                continue
            rel=p.relative_to(base)
            if p.suffix=='.py' and 'test' not in rel.parts and p.name not in ('sitecustomize.py','usercustomize.py'):
                info=zipfile.ZipInfo(rel.as_posix())
                info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info,p.read_bytes())
    for n in REF:
        name=Path(n).name
        if n.startswith('licenses/'):
            src=Path('/usr/share/doc')/name/'copyright' if name in pkgs else Path('/usr/share/common-licenses')/name
        elif n.startswith('rt/lib/python3.12/lib-dynload/'):
            src=base/'lib-dynload'/name
        elif n.startswith('rt/lib/') and n!='rt/lib/python312.zip':
            src=Path('/usr/lib/x86_64-linux-gnu')/name
        elif n=='rt/bin/python3.12':
            src=Path('/usr/bin/python3.12')
        else:
            continue
        write(out/n,src.read_bytes())
    for n in ['p312','check.sh','grid.sh','rt/bin/python3.12','rt/lib/ld-linux-x86-64.so.2']:
        (out/n).chmod(0o700)

def system(n):
    return n.startswith(('licenses/','rt/')) or n=='versions.txt'

def inspect(out, allow, partial=False):
    changes=[]
    pins=[]
    for n,h in REF.items():
        if partial and n.startswith('synthetic/'):
            continue
        f=out/n
        need(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(out),n)
        actual=sha(f)
        if actual!=h:
            need(system(n),'digest mismatch '+n)
            changes.append(n)
        pins.append(actual+'  '+n+'\n')
    if changes:
        print('Different Ubuntu files',len(changes),changes)
    need(not changes or allow,'Ubuntu runtime differs. Inspect versions before using --allow-os-drift.')
    return ''.join(pins).encode(),changes

def build(out, wheels, allow):
    need(sys.platform=='linux' and platform.machine()=='x86_64' and
         sys.version_info[:2]==(3,12) and platform.freedesktop_os_release().get('VERSION_ID')=='24.04'
         and platform.freedesktop_os_release().get('ID')=='ubuntu', 'Use x86-64 Ubuntu 24.04 and Python 3.12')
    need(not os.getenv('SLURM_JOB_ID') and len(os.sched_getaffinity(0))>=8,'prepare offline on eight or more physical cores')
    need(not out.is_relative_to(ROOT) and not out.exists(), 'use a new output path outside the export')
    need(shutil.disk_usage(out.parent).free>=600*1024**2,'reserve 600 MiB')
    for n,h in WHEELS.items():
        need(sha(wheels/n)==h,'missing or different wheel '+n)
    os.umask(0o077)
    out.mkdir()
    with zipfile.ZipFile(ROOT/'rank-specific-ann-source.zip') as z:
        for n in FILES:
            write(out/n,z.read('upstream/scnet8/'+n))
    for n,txt in EXTRA.items():
        if n!='versions.txt':
            write(out/n,txt.encode())
    for n in WHEELS:
        write(out/'wheels'/n,(wheels/n).read_bytes())
    runtime(out)
    inspect(out,allow,True)
    for n in ['temp','.mpl']:
        (out/n).mkdir()
    env=dict(PATH='/usr/bin:/bin',HOME=str(out/'temp'), LC_ALL='C')
    for args in [['setup_offline.py'],['mini.py','reference'],['mini.py','local']]:
        subprocess.run([str(out/'p312'),'-u',*args],cwd=out,env=env,check=True)
    pins,changes=inspect(out,allow)
    write(out/'SHA256SUMS',pins)
    print('PASS synthetic reference and local rerun. Corpus queries 0. Ubuntu changes',len(changes))

def verify(out,allow):
    pins,changes=inspect(out,allow)
    need((out/'SHA256SUMS').read_bytes()==pins,'manifest does not describe the runtime')
    print('PASS 125 service files. Ubuntu changes',len(changes),'manifest',digest(pins))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('check')
    sub.add_parser('index')
    sub.add_parser('fetch').add_argument('wheels',type=Path)
    for mode in ('build','verify'):
        m=sub.add_parser(mode)
        m.add_argument('out',type=Path)
        m.add_argument('--allow-os-drift',action='store_true')
        if mode=='build':
            m.add_argument('--wheels',type=Path,required=True)
    a=p.parse_args()
    check()
    if a.mode=='index':cache(None,True)
    if a.mode=='fetch':cache(a.wheels)
    if a.mode=='build':build(a.out.resolve(),a.wheels.resolve(),a.allow_os_drift)
    if a.mode=='verify':verify(a.out.resolve(),a.allow_os_drift)
if __name__=='__main__':
    main()
