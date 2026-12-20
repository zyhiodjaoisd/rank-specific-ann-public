"""Post hoc check of within-question co-occurrence on the D/E holdout. No reselection."""
import csv
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
p=d.parent
t=d/'tables'
def ct(x):return int(np.count_nonzero(x))
def hits(x,y):return (x[:,:,None]==y[:,None,:]).any(1)
def records(name):
    with (t/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
gold=np.load(p/'gold.npy')[1558:]
gt=np.load(p/'seed11/fp32_exact.npz')['ids'][1558:,:5]
annot=hits(gold,gt)
assert ct(annot[:,0])==1661
hold=np.load(t/'holdout.npz')
rows=[]
for r in records('pairs'):
    if r['pool']!='holdout' or r['arm'] not in ('D','E'):continue
    s,a,b,H,P=(r[k] for k in ['seed','arm','basis','H','P'])
    sub=d/('s'+s);src=p/'seed11' if s=='11' else sub
    hf=sub/'E_low_eval.npz' if int(H[1:])<128 else src/(a+'_eval.npz')
    h=hits(np.load(hf)[H+'_ids'][1558:],gt)
    q=hits(np.load(src/'fp32_pq_eval.npz')[P+'_ids'][1558:],gt)
    # One event per question. A tail gain may coincide with other missing targets.
    head=annot[:,0]&q[:,0]&~h[:,0]
    tail=((~annot&h&~q)[:,3:]).any(1)
    loss=hold[f'{s}_{a}_{b}']
    assert np.array_equal(head,loss[1,:,1]>loss[0,:,1])
    assert np.array_equal(loss[0,:,0],h.sum(1)) and np.array_equal(loss[1,:,0],q.sum(1))
    full_p=loss[1,:,2]>loss[0,:,2]
    full_h=loss[0,:,2]>loss[1,:,2]
    recall_h_ge=h.sum(1)>=q.sum(1)
    assert ct(head)==int(r['first_Ponly']) and ct(full_p)==int(r['P_only'])
    rows.append(dict(seed=s,arm=a,basis=b,H=H,P=P,n=2000,P_only_annotated_first=ct(head),
        H_only_unannotated_tail=ct(tail),same_question=ct(head&tail),
        same_given_head_pct=round(100*ct(head&tail)/ct(head),3) if ct(head) else 'NA',
        head_with_H_recall_ge=ct(head&recall_h_ge),head_with_P_only_complete=ct(head&full_p),
        head_with_H_only_complete=ct(head&full_h),P_only_complete=ct(full_p),H_only_complete=ct(full_h)))
with (t/'cooccurrence.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('PASS co-occurrence',len(rows))
