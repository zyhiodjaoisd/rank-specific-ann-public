"""Check or fetch the ten public inputs. Python 3.11+, standard library only."""
import argparse, concurrent.futures, datetime, hashlib, json, os, re, sys, tempfile, time, urllib.error
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'rebuild'))
from fetch import download, download_mu, extract_mu
MANIFEST=BASE/'public-inputs.json'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def need(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('--fetch',action='store_true',help='Allow public HTTPS requests for missing inputs.')
    p.add_argument('--report',type=Path)
    p.add_argument('--workers',type=int,choices=(1,2,3),default=2)
    p.add_argument('--only',action='append')
    a=p.parse_args()
    root=a.raw.resolve()
    need(not root.is_relative_to(BASE) and not BASE.is_relative_to(root),'use a separate raw directory')
    if a.fetch:root.mkdir(exist_ok=True,parents=True)
    items=json.loads(MANIFEST.read_bytes())
    need(len(items)==10 and sha(MANIFEST)=='d285d781023d2bc43f773ae868f350c8631e385fea37ccc10f9a625382d760f4','input inventory')
    if a.only:need(set(a.only)<=set(items),'unknown input')
    if a.report:need(not a.report.exists() and not a.report.resolve().is_relative_to(BASE) and not a.report.resolve().is_relative_to(root),'new report outside both folders required')
    def run(n):
        rec=items[n]
        dst=root/n
        expected=rec['sha256']
        t=time.monotonic()
        result=dict(name=n,expected=expected,method='local')
        try:
            need(not dst.is_symlink() and dst.resolve().is_relative_to(root),n)
            if not dst.exists() and a.fetch:
                result['method']='public_https'
                dst.parent.mkdir(exist_ok=True,parents=True)
                for attempt in range(3):
                    try:
                        with tempfile.TemporaryDirectory(dir=dst.parent) as td:
                            tmp=Path(td)/'download'
                            if n=='musique.jsonl':
                                source=Path(td)/'musique.zip'
                                download_mu(source)
                                extract_mu(source,tmp)
                            else:
                                download(rec['url'],tmp)
                            need(sha(tmp)==expected,'unexpected content')
                            need(not dst.exists(),'input appeared')
                            os.link(tmp,dst)
                        break
                    except (OSError,urllib.error.URLError) as exc:
                        if attempt==2:raise
                        time.sleep(2**attempt)
            result.update(bytes=dst.stat().st_size,sha256=sha(dst))
            need(result['sha256']==expected,'unexpected content')
            result['status']='pass'
        except Exception as ex:
            result['status']='error'
            if type(ex) is ValueError:print(n, str(ex).split("?")[0][:90],flush=True)
            result['reason']=type(ex).__name__+((' '+str(ex.code)) if isinstance(ex,urllib.error.HTTPError) else '')
        result['seconds']=round(time.monotonic()-t,2)
        print(n,result['status'],result.get('reason',result.get('bytes')),result['seconds'],flush=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        rows=list(pool.map(run,[n for n in items if not a.only or n in a.only]))
    data=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),manifest=sha(MANIFEST),items=rows)
    if a.report:
        with a.report.open('x',encoding='utf8') as f:json.dump(data,f,indent=2)
    need(all(r['status']=='pass' for r in rows),'incomplete acquisition. Retain verified files. Check the listed providers or supply exact local copies and rerun.')
    print('PASS',len(rows),'inputs',sum(r['bytes'] for r in rows),'bytes')
if __name__=='__main__':main()
