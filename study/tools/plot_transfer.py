"""Rank repairs in the two transfer studies on a common points scale."""
from pathlib import Path
import sys,csv
import figures as f
from figures import plt,INK,TEAL,RUST,LIGHT,DARK,WHITE,PALE,sign
R=Path(__file__).resolve().parents[1]
src=Path(sys.argv[1]) if len(sys.argv)>1 else R/'checks/transfer'
f.out=Path(sys.argv[2]) if len(sys.argv)>2 else R/'work/rendered'
f.out.mkdir(exist_ok=True,parents=True)
with (src/'repairs.csv').open() as h:
    data={(r['study'],r['encoder'],r['repair']):r for r in csv.DictReader(h) if r['basis']=='high'}
assert len(data)==16
fig=plt.figure(figsize=(7,2.12))
ax=fig.add_axes([0,0,1,1])
ax.set(xlim=(0,504),ylim=(153,0))
ax.axis('off')
def text(x,y,s,size=8.4,b=False,a='left',color=INK):
    ax.text(x,y,s,size=size,weight=('bold' if b else 'normal'),ha=a,va='center',color=color)
def line(x1,y1,x2,y2,c=LIGHT,w=.65):
    ax.plot([x1,x2],[y1,y2],color=c,lw=w,zorder=1)
def dot(j,x,y):
    c=[TEAL,RUST][j]
    ax.plot(x,y,['o','s'][j],ms=4.2,mec=c,mfc=[TEAL,WHITE][j],mew=1.08,zorder=3)
ys=[38,61,84,107]
text(3,9,'Repair',9.2,True)
for y,t in zip(ys,['Original','Restore 1','Restore 2','Restore both']):
    text(3,y,t,8.45,t=='Original')
    if t in ['Original','Restore 2']:ax.axhspan(y-11.5,y+11.5,fc=PALE,lw=0,zorder=0)
line(278,0,278,132,DARK,.58)
for left,key,title in [(68,'enriched','(a) HotpotQA'),(292,'wiki','(b) 2Wiki')]:
    text(left-1,9,title,9.4,True)
    text(left+127,9,'n = 1,990' if key=='enriched' else 'n = 1,036',8.1,False,'right',DARK)
    def xpos(t):return left+(t+5.9)*18.9
    for t in range(-5,1):
        x=xpos(t)
        line(x,24,x,120,DARK if t==0 else LIGHT,1.05 if t==0 else .64)
        text(x,127,str(t).replace('-','−'),8,False,'center',DARK)
    for j,(enc,name,c,x) in enumerate([('bge','BGE',TEAL,left+153),('e5','E5',RUST,left+193)]):
        dot(j,x-12,9)
        text(x+3,9,name,8.5,True,'center',c)
        for y,repair in zip(ys,['native','rank1','rank2','both']):
            r=data[key,enc,repair]
            m,l,h=[float(r[t]) for t in ('pp','lo','hi')]
            assert int(r['n'])==(1990 if key=='enriched' else 1036)
            assert -5.9<l<=m<=h<.9
            u=y+[-4,4][j]
            line(xpos(l),u,xpos(h),u,c,1.06)
            for v in [l,h]:line(xpos(v),u-1.8,xpos(v),u+1.8,c,.78)
            dot(j,xpos(m),u)
            text(x+1,y,sign(m),8.45,False,'center',c)
line(0,22,503,22,DARK,.7)
line(0,119,503,119,DARK,.7)
text(252,144,'Complete evidence coverage, HNSW − refined IVF-PQ (pp)',8.8,True,'center')
f.save(fig,'transfer')
