from test_l3 import check,subset
from analyze_l3 import compute,encode
import math
check()
f=subset()
groups=[(0,1,2,3),(4,5,6,7)]
for k in (1,2):
    rows={}
    for rep,arm,idx in f['schedule']():
        s=1 if idx>=2 else k
        rows[rep,arm,idx]=[8000*s,4000,4000*s,2000000*s,1900*s,1000000*s]
    windows,rounds,effects=compute(rows,groups)
    assert len(windows)==64 and len(rounds)==112 and len(effects)==28
    for row in effects:
        target=1 if row['metric'] in ('ins_per_query','cycles_per_enabled_ns') else k
        assert math.isclose(row['ratio'],target)
print('PASS artificial flat and twofold contrasts including QPS sign')
