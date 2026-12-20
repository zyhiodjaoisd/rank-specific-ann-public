"""Recompute four placement rounds and the independent event-counter diagnostic."""
import json
from pathlib import Path
import sys
import numpy as np
import counter_math

root=Path(__file__).resolve().parents[1]
source=root/'study/checks/placement'
sys.path.insert(0,str(source))
from test_l3 import subset
from analyze_l3 import ARMS,compute,encode

def need(condition,label):
    if not condition:raise ValueError(label)

def main():
    if not __debug__:raise RuntimeError('Use assertions')
    m=root/'measurements'
    counters=json.loads((m/'counters.json').read_bytes())
    need(counter_math.check(counters)==(root/'study/tables/scaling/counters.csv').read_bytes(),'counter rows')
    meta=json.loads((m/'layouts.json').read_bytes())
    with np.load(m/'placement.npz',allow_pickle=False) as z:
        ns=z['latency']
    need(ns.shape==(64,2000) and ns.dtype.kind=='i' and np.all(ns>0),'placements')
    funcs=subset()
    groups=funcs['topology'](meta['topo'])
    rows={}
    for k,data,times in zip(funcs['schedule'](),meta['windows'],ns,strict=True):
        rep,arm,idx,info,h=data
        need(k==(rep,arm,idx),'window key')
        cores=funcs['layouts'](groups,rep)[idx]
        need([c[0] for c in info]==list(cores),'cores')
        name,mode=ARMS[arm]
        need(h==funcs['expected'][name][int(mode=='full')],'ordered ID checksum')
        order=np.random.default_rng(meta['seed']+rep).permutation(2000)
        for lane,(cpu,start,end,faults,(count,on,ran,cy,ins)) in enumerate(info):
            x=times[order[lane::4]]
            need(0<x.sum()<=end-start and count==2 and faults==0,'window times')
        rows[k]=funcs['stats'](info,times)
    windows,pairs,effects=compute(rows,groups)
    for name,values in [('windows',windows),('pairs',pairs),('effects',effects)]:
        ref=m/'windows.csv' if name=='windows' else source/'placement-193304'/(name+'.csv')
        need(ref.read_bytes()==encode(values),name+' estimates')
    print('PASS placement diagnostic, 128000 request times across 64 windows and four rounds')

if __name__=='__main__':
    main()
