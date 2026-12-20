"""Supplementary concurrency figure for the archived build-11 service run."""
from pathlib import Path
import argparse
import numpy as np
import figures as fig
import check_scaling as checks

def render(out):
    out.mkdir(parents=True,exist_ok=True)
    fig.out=out
    raw,p=checks.grid()
    assert (checks.D/'settings.csv').read_bytes()==raw
    assert (checks.D/'questions.csv').read_bytes()==checks.questions(p)
    rows=fig.rows('scaling/settings.csv')
    with np.load(checks.B/'scnet_times.npz',allow_pickle=False) as f:
        med={(k,w):np.median(np.stack([f[f'{k}_{w}_{i}'][:,0] for i in range(5)]),axis=0)
             for w in [1,8] for k in ['E256','P48x200']}
    F=fig.plt.figure(figsize=(6.28,2.66),dpi=150)
    ax=F.add_axes([.088,.205,.377,.612])
    bx=F.add_axes([.59,.205,.385,.612])
    F.text(.016,.928,'(a)  Search time by question',weight='bold',fontsize=9.3)
    F.text(.534,.928,'(b)  Search time by setting',weight='bold',fontsize=9.3)
    for a in (ax,bx):
        a.set_axisbelow(True)
        a.grid(axis='y',color=fig.LIGHT,lw=.56)
    ax.set(xlim=(-3,4),ylim=(0,102),xticks=[-3,-2,-1,0,1,2,3,4],
           yticks=[0,25,50,75,100],ylabel='Cumulative share (%)',xlabel='E256 minus P48×200 (ms)')
    ax.axvline(0,lw=.82,color=fig.DARK,ls=':',zorder=1)
    for w,c,ls,marker in [(1,fig.INK,'-','o'),(8,fig.RUST,'--','s')]:
        d=np.sort(med['E256',w]-med['P48x200',w])/1e6
        assert len(d)==2000 and sum(d<0)=={1:2000,8:81}[w] and -3<d[0]<d[-1]<4
        ax.step(np.r_[-3,d,4],np.r_[0,np.arange(1,2001)/20,100],where='post',lw=1.25,color=c,ls=ls,zorder=3)
        ax.plot(np.median(d),50,marker,ms=4.0,color=c,mec='white',mew=.45,zorder=5)
    for x,y,label,c in [(-1.20,36,'1 worker\n−1.63',fig.INK),(.24,78,'8 workers\n+1.72',fig.RUST)]:
        ax.text(x,y,label,va='center',ha='left',color=c,fontsize=8.05,weight='bold',linespacing=1.23,bbox=dict(fc='white',ec='none',pad=1.1))
    bx.set(xlim=(-.1,3.15),ylim=(.93,2.86),xticks=range(4),xticklabels=['1','2','4','8'],
           yticks=[1,1.5,2,2.5],ylabel='Time relative to 1 worker (×)',xlabel='Workers')
    for row in sorted(rows,key=lambda r:r['setting'] in ('E256','P48x200')):
        vals=np.array([float(row['search_p50_ms_w'+str(w)]) for w in [1,2,4,8]])
        h=row['family']=='HNSW'
        bold=row['setting'] in ('E256','P48x200')
        color=(fig.TEAL if bold else '#95C5C1') if h else (fig.RUST if bold else '#E5A282')
        bx.plot(range(4),vals/vals[0],lw=1.3 if bold else .58,color=color,
                marker=('o' if h else 's') if bold else None,ms=3.8,
                ls='-' if h else '--',mfc=color if h else 'white',mew=.85,zorder=4 if bold else 2)
    bx.text(.1,2.62,'HNSW (21)',color=fig.TEAL,weight='bold')
    bx.text(.1,2.41,'1.82–2.73× at 8',color=fig.TEAL,fontsize=8.1)
    bx.text(.1,2.06,'Refined IVF-PQ (6)',ha='left',color=fig.RUST,weight='bold')
    bx.text(.1,1.85,'1.00–1.04× at 8',ha='left',color=fig.RUST,fontsize=8.1)
    for text in bx.texts:
        text.set_bbox(dict(fc='white',ec='none',pad=1.2))
    fig.save(F,'scaling')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=fig.ROOT/'work'/'rendered')
    render(ap.parse_args().out)
