"""Independently check intervention choices, held-out rows and timing tables."""
import sys,csv,hashlib,json,subprocess
import numpy as np
from pathlib import Path
if not __debug__:raise RuntimeError("Keep assertions enabled")
p=Path(__file__).resolve().parent
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
for line in (p/"SHA256SUMS").read_text().splitlines():
    h,f=line.split("  ",1)
    assert h==hashlib.sha256((p/f).read_bytes()).hexdigest(),f
subprocess.run([sys.executable,"-B",str(p/"score.py"),str(out)],check=True,stdout=subprocess.DEVNULL)
subprocess.run([sys.executable,"-B",str(p/"complement.py"),str(out)],check=True,stdout=subprocess.DEVNULL)
for key in ["complement","cases","rows","coverage","decisions","contrasts","conditional","latency"]:
    f=key+".csv"
    assert (p/f).read_bytes()==(out/f).read_bytes(),f
def csvrows(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
rows=csvrows("rows.csv");ts=csvrows("latency.csv")
for tag in ["main","external"]:
    sample=json.loads((p/(tag+"_sample.json")).read_text())
    info=json.loads((p/(tag+"_environment.json")).read_text())
    assert info["query_sha"]==hashlib.sha256((p/(tag+"_q.npy")).read_bytes()).hexdigest()
    n=len(sample)
    x=dict(np.load(p/(tag+"_run.npz")))
    rank=x["ranked"]
    equal=rank[:,0,:2,None]==rank[:,1,None,:2]
    trigger=np.where(equal[:,0,1]&~equal[:,1,0],1,np.where(equal[:,1,0]&~equal[:,0,1],0,-1))
    assert np.array_equal(trigger,x["trigger"])
    d=[r for r in rows if r["pool"]==tag]
    assert len(d)==n
    truth=np.full((n,max(len(a[3]) for a in sample)),-1)
    for i,(_,_,_,gold) in enumerate(sample):truth[i,:len(gold)]=gold
    good=(((x["paths"][:,:,:,None]==truth[:,None,None,:]).any(axis=2))|(truth[:,None,:]<0)).all(axis=2)
    for j,key in enumerate(["H","P","ruleH","best","merge"]):
        assert np.array_equal(good[:,j],[int(r[key]) for r in d])
        raw=np.sort(x["ns"][:,:,j,1].reshape(-1))/1e6
        a=(len(raw)-1)*.95;l=int(a)
        obs=raw[l]+(raw[l+1]-raw[l])*(a-l)
        ref=next(r for r in ts if r["pool"]==tag and r["strategy"]==key and r["round"]=="-1")
        assert abs(float(ref["full_p95"])-obs)<1e-6
    print(tag,n,"rows verified",15*n,"timed outputs")
print("Eight CSV files byte-identical",sys.version.split()[0],np.__version__)
