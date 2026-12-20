"""Validate the numerical claims against released tables or regenerated tables."""
import csv,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
if not __debug__:raise RuntimeError('Remove -O')
replay='--replayed' in sys.argv
C=R/'checks'
T=R/'work/paired/paired/tables' if replay else C
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def rows(name,**kw):
    return [z for z in read(T/(name+'.csv')) if all(z[k]==v for k,v in kw.items())]
if replay:
    for n in ['pairs','positions','intervals_pp','mechanism','cooccurrence','degree']:
        assert rows(n)==read(C/(n+'.csv')),n
groups={'A':[-69,-74,-101],'B':[-68,-76,-96],'C':[-60,-66,-94],'D':[45,49,24],'E':[115,110,87]}
def pair(a,b,p='holdout'):
    return sorted(rows('pairs',arm=a,basis=b,pool=p),key=lambda z:int(z['seed']))
def vec(x,k='full_gap'):return [int(z[k]) for z in x]
for a,g in groups.items():assert vec(pair(a,'fixed'))==g
for a,b,g in [('D','low',[-124,-123,-132]),('D','high',[-41,-5,-34]),('E','low',[-110,-98,-126]),('E','high',[-26,-26,-32])]:
    assert vec(pair(a,b))==g
    assert len(pair(a,'mid'))==1
e=pair('E','high')
assert all(z['H']=='H256' and z['P']=='P128x400' for z in e)
assert vec(e,'first_gap')==[-26,-24,-33] and vec(e,'fix_gap')==[-7,-7,-11]
assert vec(pair('E','high','original'))==[-5,-6,-7] and vec(pair('E','high','additional'))==[3,4,1]
assert vec(pair('E','high','holdout_strict'))==vec(e)
assert [sum(vec(e,u+'_full')) for u in 'HP']==[4402,4486]
assert [round(sum(float(z[u+'_R5']) for z in e)/3,2) for u in 'HP']==[98.26,98.0]
x=rows('intervals_pp',arm='E',basis='high',metric='full')[0]
assert [round(float(x[k]),2) for k in ['mean_available','seed_t_lo','seed_t_hi','question_lo','question_hi']]==[-1.4,-1.83,-.97,-2.02,-.82]
delta=[]
for i,g in enumerate([1661,775,257,133,94],1):
    s=rows('positions',arm='E',basis='high',pool='holdout',rank=str(i))
    assert vec(s,'annotated')==[g]*3
    delta.append(sum(vec(s,'net')))
assert delta==[-92,9,60,39,63]
c=rows('cooccurrence',arm='E',basis='high')
assert [sum(vec(c,k)) for k in ['P_only_annotated_first','same_question','head_with_P_only_complete']]==[122,7,91]
for b,g in [('high',[220,132,88,0]),('low',[831,392,437,2])]:
    m=rows('mechanism',arm='E',basis=b,rank='45',population='all',group='H_only')
    assert [sum(vec(m,k)) for k in ['n','outside','shortlist_loss','rerank_loss']]==g
d=rows('degree',pool='holdout',basis='fixed')
assert len(d)==15 and all(float(z['median_P_only'])<float(z['median_both']) for z in d)
print('PASS controlled counts, intervals, ranks and loss stages')
diag=read((R/'work/diagnostic/replay' if replay else C)/'intervals.csv')
for i,ab in enumerate([[(337,365),(393,394),(361,390)],[(261,269),(288,287),(278,283)],[(672,469),(793,665),(815,639)]]):
    assert [(int(z['H']),int(z['P'])) for z in diag[4*i:4*i+3]]==ab
reader=read((R/'work/reader-output' if replay else C)/'audit_full.csv')
assert len(reader)==711 and all(list(z.values())[-1]=='ok' for z in reader)
t=[float(list(z.values())[3]) for z in reader if list(z.values())[0]=='T09']
assert [round(v,2) for v in t[-12:]]==[15.53,17.55,10.30,20.85,12.76,22.33,-3,-1.83,-9.73,3.71,-7.84,4.10]
print('PASS legacy contrasts and reader audit')

import subprocess,sys
subprocess.run([sys.executable,'-B',str(R/'tools/check_scnet8.py')],check=True)
subprocess.run([sys.executable,'-B',str(R/'tools/check_figures.py')],check=True)

subprocess.run([sys.executable,'-B',str(R/'tools/check_boundaries.py'),*sys.argv[1:]],check=True)

subprocess.run([sys.executable,'-B',str(R/'tools/check_transfer.py'),*sys.argv[1:]],check=True)

subprocess.run([sys.executable,'-B',str(R/'tools/check_scaling.py'),*sys.argv[1:]],check=True)
subprocess.run([sys.executable,'-B',str(R/'tools/check_counters.py')],check=True)
subprocess.run([sys.executable,'-B',str(R/'checks/placement/verify.py'),*sys.argv[1:]],check=True)
subprocess.run([sys.executable,'-B',str(R/'tools/check_submission.py')],check=True)
if replay:subprocess.run([sys.executable,'-B',str(R/'tools/service_traces.py')],check=True)
