"""CPU-only reconstruction from public documents. All generated content stays local."""
import argparse, collections, gzip, hashlib, json, os, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'rebuild'))
from shared import check, norm, read, verify, PINS, put, separate, validate_raw
def main_text(job):
    h=hashlib.sha256()
    with gzip.open(job/'passages.jsonl.gz','rb') as f:
        for i,line in enumerate(f):
            h.update(line)
            row=json.loads(line)
            check(row[0]==i,'passage order')
            yield row[2]
    check(i==999999 and h.hexdigest()==PINS['logical_sha'],'main passage checksum')
def external(raw,job):
    import duckdb
    pins=read(root/'public-inputs.json')
    for n in ['external2/validation.parquet','external2/train-00000.parquet']:
        verify(raw/n,pins[n]['sha256'])
    def key(s):return hashlib.sha256(s.encode()).digest()
    old={key(text) for text in main_text(job)}
    check(len(old)==1000000,'duplicate main passage')
    idx={}; titles=collections.defaultdict(set)
    def add(ctx):
        for t,s in zip(ctx['title'],ctx['sentences'],strict=True):
            b=norm(' '.join(s))
            if not b or key(b) in old:continue
            i=idx.setdefault(b,len(idx))
            if t:titles[i].add(t)
            if len(idx)==100000:return True
    with duckdb.connect(config={'threads':1}) as db:
        for n,target in [('validation.parquet',56038),('train-00000.parquet',100000)]:
            cur=db.execute('SELECT context FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number',[str(raw/'external2'/n)])
            while batch:=cur.fetchmany(256):
                if any(add(ctx) for ctx, in batch):break
            check(len(idx)==target,('external size',n,len(idx)))
    dest=job/'external2'
    dest.mkdir(exist_ok=True)
    for k,v in [('texts.json',list(idx)),('titles.json',{i:sorted(t) for i,t in titles.items()})]:
        f=dest/k
        if not f.exists():
            with f.open('xb') as out:out.write(json.dumps(v).encode())
        verify(f,PINS['external_public'][k])
    print('PASS 2Wiki documents and title sets',len(idx),flush=True)
def verify_all(raw,job):
    validate_raw(raw)
    for n,p in read(root/'public-inputs.json').items():verify(raw/n,p['sha256'])
    for k,v in PINS['blocks'].items():verify(job/'tokens'/k,v['input'])
    for k,v in PINS['graph'].items():verify(job/k,v)
    for k,v in PINS['external_public'].items():verify(job/'external2'/k,v)
    check(sum(1 for _ in main_text(job))==1000000,'ordered documents')
    edges=(job/'neighbors.i32').stat().st_size//4
    print('PASS 10 public inputs, 100 token blocks, 1000000 main and 100000 external passages,',edges,'directed edges')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('job',type=Path)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    raw,job=a.raw.resolve(),a.job.resolve()
    separate(job,raw)
    separate(raw,job)
    if not a.check_only:
        if job.exists():
            check(a.resume and (job/'public-build.txt').read_bytes()==PINS['logical_sha'].encode(),'use a new job directory')
        else:
            job.mkdir(parents=True)
            (job/'public-build.txt').write_bytes(PINS['logical_sha'].encode())
        for script,mark in [('corpus','corpus.json'),('graph','graph.json')]:
            if not (job/mark).exists():
                subprocess.run([sys.executable,'-B','-u',str(root/'rebuild'/(script+'.py')),str(raw),str(job)],cwd=job,check=True)
        external(raw,job)
    verify_all(raw,job)
if __name__=='__main__':main()
