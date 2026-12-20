"""Score only after both holdouts and raw path arrays have been saved."""
from pathlib import Path
import os
for k in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"]:os.environ[k]="1"
import csv,json,sys,hashlib
import numpy as np
from rule import decide,best
if not __debug__:raise RuntimeError("Keep assertions enabled")
p=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else p
out.mkdir(exist_ok=True)
def ck(f):return hashlib.sha256((p/f).read_bytes()).hexdigest()
def read(f):return json.loads((p/f).read_text())
for line in (p/"lock.sha256").read_text().splitlines():
    h,f=line.split("  ");assert ck(f)==h
for f,h in read("sample.sha256.json").items():assert ck(f)==h
def write(name,cols,rows):
    with (out/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
def wilson(w,n):
    if not n:return ["NA"]*3
    z=1.95996398454;mid=w/n;den=1+z*z/n;radius=z*np.sqrt(mid*(1-mid)/n+z*z/(4*n*n))
    return np.round([100*mid,100*(mid+z*z/(2*n)-radius)/den,100*(mid+z*z/(2*n)+radius)/den],5)
def delta(v):return [int(sum(v>0)),int(sum(v<0)),int(sum(v==0)),int(v.sum())]
names=["H","P","ruleH","best","merge","ruleP","oracleHP"]
routes=[];grouped=[];quality=[];time_rows=[];pair=[];stats=[];vectors=[];seen=set()
for tag in ["main","external"]:
    env=read(tag+"_environment.json")
    assert ck("measure.py")==env["script_sha"] and ck("sample.sha256.json")==env["sample_sha"]
    sample=read(tag+"_sample.json");n=len(sample)
    x=dict(np.load(p/(tag+"_run.npz")))
    raw,rank,s,paths,t,choice,ns,orders=[x[k] for k in ["raw5","ranked","sims","paths","trigger","choice","ns","orders"]]
    assert np.array_equal(np.sort(raw,2),np.sort(rank,2))
    assert (np.diff(s,axis=2)<=0).all() and np.isfinite(s).all()
    assert ns.shape==(3,n,5,2) and (ns>0).all() and (ns[:,:,:,1]>ns[:,:,:,0]).all()
    assert (np.sort(orders,axis=2)==np.arange(5)).all()
    labeled=np.zeros((n,7),int)
    used=set();strict=np.zeros(n,bool);topdiff=np.zeros(n,bool)
    for i,(qid,question,kind,gold) in enumerate(sample):
        assert qid not in seen and question not in seen
        seen.update([qid,question])
        assert len(gold)>=2 and not used.intersection(gold)
        used.update(gold)
        a,b=rank[i];sh,sp=s[i]
        assert t[i]==decide(a,b,sh,sp)
        common=set(a[:2])&set(b[:2])
        expect=-1
        if len(common)==1:
            u=next(iter(common))
            if list(a[:2]).index(u)!=list(b[:2]).index(u):expect=int(u==b[1])
        assert expect==t[i] and tuple(choice[i])==(max(0,expect),best(sh,sp))
        strict[i]=np.all(s[i,:,:2]>s[i,:,1:3])
        topdiff[i]=a[0]!=b[0]
        for j in range(5):
            ids=[k for k in paths[i,j] if k>=0]
            assert 5<=len(ids)==len(set(ids))<=15
            labeled[i,j]=set(gold)<=set(ids)
        assert all(np.array_equal(paths[i,2+j],paths[i,choice[i,j]]) for j in [0,1])
        labeled[i,5]=labeled[i,1 if t[i]<0 else t[i]]
        labeled[i,6]=max(labeled[i,:2])
        pair.append([tag,i,kind,t[i],*choice[i],int(strict[i]),int(topdiff[i]),*labeled[i]])
    h,r,rule,score,merge,other,oracle=labeled.T
    active=t>=0; keep=choice[:,0]; mx=choice[:,1]
    kinds=np.array([a[2] for a in sample])
    for label,use in [("all",np.ones(n,bool)),("strict",strict),("choose_H",t==0),("choose_P",t==1)]+[(z,kinds==z) for z in np.unique(kinds)]:
        eligible=use&active
        diff=(2*rule-h-r)[eligible]
        wins,loss,ties,net=delta(diff)
        grouped.append([tag,label,int(use.sum()),int(eligible.sum()),round(100*float(eligible.sum())/use.sum(),6),int(sum(eligible&(t==0))),int(sum(eligible&(t==1))),wins,loss,ties,*wilson(wins,wins+loss),int(sum(eligible&(keep!=mx))),int(sum(eligible&(rule!=score)))])
    for j,name in enumerate(names):
        v=labeled[:,j]
        quality.append([tag,name,n,int(v.sum()),round(float(100*v.mean()),6),*delta(v-h),*delta(v-r)])
    for sub,mask in [("active",active),("inactive",~active),("all",np.ones(n,bool))]:
        routes.append([tag,sub,sum(mask),sum((h!=r)&mask),sum((keep!=mx)&mask),sum((rule!=score)&mask),sum(topdiff&mask),*[sum(a[mask]) for a in labeled.T]])
    for j in [0,1,3,4]:
        v=rule-labeled[:,j]
        stats.append([tag,n,names[j],*delta(v),round(float(v.mean()*100),6)])
        c=np.zeros(4000)
        start=0 if tag=="main" else 2000
        c[start:start+n]=100*(v-v.mean())/n
        vectors.append(c)
    for rep in [-1,0,1,2]:
        m=(ns if rep==-1 else ns[rep:rep+1]).reshape(-1,5,2)/1e6
        for j in range(5):
            d=m[:,j,1]
            times=[*np.percentile(m[:,j,0],[50,95]),*np.percentile(d,[50,95]),np.percentile(d,95)/np.percentile(m[:,0,1],95),np.percentile(d,95)/np.percentile(m[:,1,1],95),*[100*(d>cap).mean() for cap in [2,3,5,10]]]
            time_rows.append([tag,rep,names[j],len(d),*np.round(times,6)])
X=np.column_stack(vectors)
se=np.linalg.norm(X,axis=0)
rng=np.random.default_rng(16122026)
V=X[:,se>0]/se[se>0]
crit=np.quantile(np.concatenate([np.abs(rng.standard_normal((250,len(X)))@V).max(axis=1) for _ in range(80)]),.95) if V.shape[1] else 0
for row,err in zip(stats,se):
    m=row[-1]
    if err==0:row.extend([0,"NA","NA","NA"])
    else:row.extend(np.round([err,crit,m-crit*err,m+crit*err],6))
write("conditional","pool subset base triggered percent choose_H choose_P wins losses ties conditional_pct wilson_lo wilson_hi disagree_best_choice disagree_best_success",grouped)
write("coverage","pool strategy n complete pct wins_H losses_H ties_H net_H wins_P losses_P ties_P net_P",quality)
write("latency","pool round strategy measurements search_p50 search_p95 full_p50 full_p95 ratio_H ratio_P over2_pct over3_pct over5_pct over10_pct",time_rows)
write("contrasts","pool n comparator wins losses ties net delta_pp se critical lo hi",stats)
write("decisions","pool subset n H_P_unequal choices_differ_vs_best outcome_diff_vs_best distinct_first H P ruleH best merge ruleP oracleHP",routes)
write("rows","pool row type trigger rule_choice max_choice strict different_top1 H P ruleH best merge ruleP oracleHP",pair)
for z in grouped:
    if z[1] in ["all","strict"]:print(*z)
for z in stats:print(*z)

