"""Pack a local review copy. Assets may require clearance prior to public release."""
from pathlib import Path
import hashlib,sys,subprocess,zipfile,json,re,os,tempfile
R=Path(__file__).resolve().parents[1]
W=R/'work'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def collect():
    fs=[p for p in R.iterdir() if p.suffix in {'.md','.json','.sha256','.txt'} and not p.name.endswith('.zip.sha256')]
    for n in ['protocols','checks','tools','upstream','paper','assets']:
        for p in (R/n).rglob('*'):
            if not p.is_file() or p.suffix in {'.log','.out','.pyc','.blg','.bbl','.aux','.tar'}:continue
            if '__pycache__' in p.parts:continue
            if p.is_symlink():raise RuntimeError('symlink '+str(p))
            fs.append(p)
    return {p.relative_to(R).as_posix():p for p in sorted(fs)}
def main():
    W.mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-B',str(R/'tools/check.py')],check=True)
    subprocess.run([sys.executable,'-B',str(R/'tools/test_import.py')],check=True)
    files=collect()
    for k,v in json.loads((R/'assets.json').read_text()).items():
        if k!='server' and sha(files['assets/'+v['name']])!=v['sha256']:raise RuntimeError(k)
    for n,p in files.items():
        if n.startswith('tools/') and n.endswith('.py'):compile(p.read_bytes(),n,'exec')
    for n in ['README.md','REBUILD.md','SERVER.md']:
        for link in re.findall(r'\]\(([^)]+)\)',files[n].read_text(encoding='utf-8')):
            if not link.startswith('http') and link not in files and not any(f.startswith(link+'/') for f in files):raise RuntimeError(link)
    tmp=W/'candidate.partial'
    name='evidence-replay.zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for n,p in files.items():z.write(p,n,compress_type=zipfile.ZIP_STORED if n.endswith('.zip') else zipfile.ZIP_DEFLATED)
        z.writestr('SHA256SUMS',''.join(sha(p)+'  '+n+'\n' for n,p in files.items()))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError('zip CRC')
        print('PASS CRC',len(z.namelist()),'entries',round(tmp.stat().st_size/2**20,2),'MiB',flush=True)
        with tempfile.TemporaryDirectory(dir=W,prefix='check_') as d:
            scratch=Path(d)
            z.extractall(scratch)
            for line in (scratch/'SHA256SUMS').read_text().splitlines():
                h,n=line.split('  ',1)
                if sha(scratch/n)!=h:raise RuntimeError(n)
            print('PASS extracted hashes',flush=True)
            for prog in [['check.py'],['replay.py','--replay'],['test_import.py']]:
                subprocess.run([sys.executable,'-X','utf8','-B','tools/'+prog[0],*prog[1:]],cwd=scratch,check=True)
    tmp.replace(R/name)
    seal=sha(R/name)+'  '+name+'\n'
    (R/(name+'.sha256')).write_text(seal,encoding='ascii')
    print('PASS fresh extraction and replay',seal)
if __name__=='__main__':main()
