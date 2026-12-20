import hashlib, json, csv,zipfile,sys
from pathlib import Path
r=Path(__file__).resolve().parent
def checksum(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
root=r/'shared'
assert (root/'comparison.md').exists() and (root/'summary/verified.json').exists()
files=sorted(f for f in root.rglob('*') if f.is_file())
files.extend(sorted((r/'pilot').glob('*/*.npy')))
files.append(r/'data/gold.npy')
files.extend(r/n for n in ('shared.log','compare_pilot.py','comparison_report.py','README.md','protocol_rq3.md','citation_audit.md','menu.json','rq3-server.tar.sha256'))
files.extend(sorted((r/'legacy_code').glob('*.*')))
assert len(list(root.glob('*/*.npy')))==208==len(list((r/'pilot').glob('*/*.npy')))
entries={f.relative_to(r).as_posix():checksum(f) for f in files}
msg="""# RQ3 validation traces

Open shared/comparison.md, then shared/summary/results.md. The pilot tree supplies the baseline raw traces for a paired ID and throughput comparison. The updated measurements are under shared. A complete transfer of the 1M vectors and indexes is needed only to rerun the grid or independent distance scoring. For the latter, extract this ZIP into the matching extracted rq3-server directory, then run bash run.sh report shared. To check only the paired raw traces, run python3 compare_pilot.py shared and python3 comparison_report.py with NumPy available. The original launcher is preserved under legacy_code. These WSL2 runs cannot substitute for dedicated-host measurements.
"""
z=r/'rq3-validation.zip'
with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as ar:
    for f in files:ar.write(f,f.relative_to(r).as_posix())
    ar.writestr('START.md',msg);ar.writestr('validation_manifest.json',json.dumps(entries,indent=2))
with zipfile.ZipFile(z) as ar:
    for k,h in entries.items():assert hashlib.sha256(ar.read(k)).hexdigest()==h,k
z.with_suffix('.zip.sha256').write_bytes((checksum(z)+'  '+z.name+'\n').encode('ascii'))
print('PASS',len(entries),'entries',z.stat().st_size,checksum(z))

