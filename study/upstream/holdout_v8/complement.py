"""Post hoc examination. Does merging recover gold that neither path covers?"""
from pathlib import Path
import csv,json,sys
import numpy as np
p=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else p
summary=[];details=[]
for tag in ["main","external"]:
    with (out/"rows.csv").open() as f:rows=[r for r in csv.DictReader(f) if r["pool"]==tag]
    sample=json.loads((p/(tag+"_sample.json")).read_text())
    x=dict(np.load(p/(tag+"_run.npz")))
    totals=np.zeros(10,int)
    for i,(r,s) in enumerate(zip(rows,sample,strict=True)):
        truth=set(s[3])
        h,b,m=[set(x["paths"][i,j])-{ -1 } for j in (0,1,4)]
        a=truth<=h;z=truth<=b;merged=truth<=m;either=a or z
        rescued=merged and not either
        lost=either and not merged
        miss=int(r["trigger"])>=0 and r["oracleHP"]>r["ruleH"]
        assert [int(a),int(z),int(merged),int(either)]==[int(r[k]) for k in ("H","P","merge","oracleHP")]
        flags=[rescued,lost,rescued and truth<=(h|b),rescued and not truth<=(h|b),merged and not int(r["best"]),int(r["best"]) and not merged,miss,miss and merged,rescued and int(r["trigger"])>=0,lost and int(r["trigger"])>=0]
        totals+=np.array(flags,int)
        if rescued or lost or miss:
            ids=lambda x:" ".join(map(str,sorted(x)))
            details.append([tag,i,int(rescued),int(lost),int(miss),r["trigger"],ids(truth),ids(truth-h),ids(truth-b),ids(truth-m),ids(truth-(h|b)),ids(truth-set(x["ranked"][i,0])),ids(truth-set(x["ranked"][i,1]))])
    summary.append([tag,*totals]);print(tag,*totals)
for name,head,body in [("complement","pool rescue loss union_enough new_gold better_best worse_best conditional_error merge_fixes rescue_active loss_active",summary),("cases","pool row rescue loss conditional_error trigger gold H_missing P_missing merge_missing union_missing H5_missing P5_missing",details)]:
    with (out/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f);w.writerow(head.split());w.writerows(body)
