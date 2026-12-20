"""Plot the four paired rounds. Default output is outside the archived evidence."""
from pathlib import Path
import argparse,csv,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'tools'))
import figures as fig
from figures import plt,INK,LIGHT,DARK,TEAL,RUST,WHITE,Line2D

def data(name):
    with (here/'placement-193304'/name).open(newline='',encoding='ascii') as f:
        return list(csv.DictReader(f))
settings=[('E256','E256',TEAL,'o',TEAL),('P48x200','P48×200',RUST,'s',WHITE)]
stats={(r['setting'],r['path'],r['metric']):r for r in data('effects.csv')}
pairs={(r['setting'],r['path'],r['metric'],int(r['rep'])):r for r in data('pairs.csv')}
def points(key,i):
    r=stats[key] if i is None else pairs[key+(i,)]
    return [float(r[n]) for n in ['compact','split']]
def draw():
    f=plt.figure(figsize=(7.15,3.00))
    a=f.add_axes([.103,.199,.34,.546])
    b=f.add_axes([.63,.199,.331,.546])
    f.text(.026,.942,'(a)  Full-path tail latency',size=10,weight='bold',va='center')
    f.text(.518,.942,'(b)  Search cost after splitting',size=10,weight='bold',va='center')
    a.set_xlim(-.40,1.4)
    a.set_ylim(4.93,5.51)
    a.set_xticks([0,1],['One group\n4 + 0 or 0 + 4','Two groups\n2 + 2'])
    a.set_yticks([5.,5.1,5.2,5.3,5.4,5.5])
    a.set_ylabel('P95 (ms)')
    a.grid(axis='y',color=LIGHT,lw=.55)
    a.set_axisbelow(True)
    b.set_ylim(-.52,3.52)
    b.set_xlim(-13.3,1.05)
    b.set_yticks([2.5,.5],['Mean time','Cycles per\ninstruction'])
    b.tick_params(axis='y',length=0,pad=6)
    b.set_xticks([-12,-9,-6,-3,0])
    b.set_xlabel('Change from one group (%)')
    b.set_axisbelow(True)
    b.grid(axis='x',color=LIGHT,lw=.55)
    b.axvline(0,color=DARK,lw=.75)
    b.axhline(1.5,color=LIGHT,lw=.65)
    handles=[]
    for j,(s,label,c,m,fill) in enumerate(settings):
        handles.append(Line2D([],[],marker=m,color=c,markerfacecolor=fill,lw=1.6,ms=5,label=label))
        for i in range(4):
            v=points((s,'full','p95_ms'),i)
            a.plot([0,1],v,lw=.7,color=c,alpha=.34,zorder=2)
            a.plot([0,1],v,linestyle='',marker=m,ms=2.55,mew=.6,mec=c,mfc=fill,alpha=.72,zorder=3)
        v=points((s,'full','p95_ms'),None)
        a.plot([0,1],v,marker=m,mec=c,mfc=fill,ms=5.4,lw=1.65,color=c,zorder=4)
        for x,y in enumerate(v):
            a.text(x+.071*(2*x-1),y,f'{y:.3f}',color=c,size=8.6,weight='bold',
                   ha=['right','left'][x],va='center',bbox=dict(fc='white',ec='none',pad=.45))
        for k,metric in enumerate(['mean_ms','cpi']):
            y=2.78-2*k-.56*j
            key=(s,'search',metric)
            x=float(stats[key]['split_change_pct'])
            for off in range(4):
                u,v=points(key,off)
                b.plot(100*(v/u-1),y+(off-1.5)*.109,marker=m,color=c,
                       mfc=fill,mew=.74,ms=3.25,alpha=.68,zorder=3)
            b.plot(x,y,marker=m,ms=5.6,mec=c,mfc=fill,mew=1.15,zorder=4)
            b.text(x+(1 if j==0 else -1)*.67,y,fig.sign(x)+'%',color=c,size=8.6,
                   weight='bold',ha=['left','right'][j],va='center',
                   bbox=dict(fc='white',ec='none',pad=.45))
    f.legend(handles=handles,frameon=False,loc='center left',bbox_to_anchor=(.016,.836),
             ncol=2,columnspacing=1.3,handletextpad=.45,fontsize=8.7)
    f.text(.476,.836,'Large symbols show geometric means over four rounds.',va='center',size=8,color=DARK)
    fig.save(f,'placement')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=here.parents[1]/'work/rendered')
    fig.out=ap.parse_args().out
    fig.out.mkdir(exist_ok=True,parents=True)
    draw()
