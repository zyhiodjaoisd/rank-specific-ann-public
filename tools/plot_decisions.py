"""Figure 6. Use the full calibration grid and a paired evaluation, without smoothing."""
from pathlib import Path
import sys,csv
from figures import plt,INK,TEAL,RUST,LIGHT,DARK,WHITE,NullLocator
import figures
R=Path(__file__).resolve().parents[1]
src=Path(sys.argv[1]) if len(sys.argv)>1 else R/'checks/boundaries'
figures.out=Path(sys.argv[2]) if len(sys.argv)>2 else R/'work/rendered'
figures.out.mkdir(parents=True,exist_ok=True)
with (src/'performance.csv').open() as f:
    data=[r for r in csv.DictReader(f) if r['axis']=='p95_ms' and r['rule']=='Recall1']
def choose(w,tag):
    z=[r for r in data if r['tag']==tag and int(r['workers'])==w]
    assert len(z)==1
    return z[0]
f=plt.figure(figsize=(7,2.57))
a=f.add_axes([.122,.19,.356,.667])
b=f.add_axes([.544,.19,.441,.667])
for ax in [a,b]:
    ax.set(ylim=(-62,174))
    ax.set_yticks([-50,0,50,100,150])
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.55,color=LIGHT)
    ax.axhline(0,c=DARK,lw=.9)
    ax.tick_params(pad=2)
a.set_ylabel('Net complete questions',labelpad=3)
a.set_title('(a) Fixed and merge limits',loc='left',size=9.3,weight='bold',pad=7)
a.set_xticks([0,1,2,3],['1','2','4','8'])
a.set(xlim=(-.48,3.48),xlabel='Workers')
for j,label in enumerate(['3ms','4ms','MergeP95']):
    for i,w in enumerate([1,2,4,8]):
        r=choose(w,label)
        assert r['met']=='1'
        y=int(r['gain'])
        x=i+(j-1)*.21
        c=[INK,TEAL,RUST][j]
        a.plot(x,y,['o','s','D'][j],ms=4.4,mew=1,mfc=WHITE if j==0 else c,mec=c,
               label=(['3 ms','4 ms','Merge P95'][j] if i==0 else None),zorder=4)
        if y:
            a.vlines(x,min(y,0),max(y,0),color=c,lw=.9)
            a.annotate(f'{y:+}'.replace('-','−'),(x,y),xytext=((-6 if y==-8 else 14 if y==-39 else 0),6 if y>0 or y==-8 else -2),
              textcoords='offset points',ha='center',fontsize=8,weight='bold',color=c)
a.legend(ncol=1,loc='upper left',frameon=False,fontsize=8.1,borderpad=.12,handlelength=1.05,handletextpad=.45)
b.set_title('(b) All eight-worker limits',loc='left',size=9.3,weight='bold',pad=7)
z=sorted([r for r in data if r['tag']=='break' and r['workers']=='8'],key=lambda r:float(r['limit']))
assert len(z)==27 and all(r['met']=='1' for r in z)
x=[float(r['limit']) for r in z];y=[int(r['gain']) for r in z]
b.set_xscale('log');b.set_xlim(2.8,44)
b.set_xticks([3,4,6,8,12,20,30,40],[3,4,6,8,12,20,30,40])
b.xaxis.set_minor_locator(NullLocator())
b.set_xlabel('Calibration P95 limit (ms, log scale)')
b.step(x,y,where='post',color=INK,linewidth=1.18)
for u,v in zip(x,y):
    b.plot(u,v,'o',ms=3.1,mec=INK,mfc=WHITE,mew=.8)
for t,name,xy in [('4ms','4 ms',(5.9,150)),('MergeP95','Merge',(11.5,88))]:
    r=choose(8,t)
    xx,yy=float(r['limit']),int(r['gain'])
    c=TEAL if t=='4ms' else RUST
    b.plot(xx,yy,'s' if t=='4ms' else 'D',ms=4.8,mfc=c,mec=c,zorder=5)
    b.annotate(name,(xx,yy),xytext=xy,fontsize=8.4,weight='bold',color=c,
          arrowprops=dict(arrowstyle='-',color=c,lw=.7,shrinkB=3.5),bbox=dict(fc=WHITE,ec='none',pad=.4))
b.text(9.5,-41,'Recall@5 wins',size=7.9,color=DARK)
b.text(14,128,'Recall@1 wins',size=7.9,color=DARK)
figures.save(f,'decisions')
