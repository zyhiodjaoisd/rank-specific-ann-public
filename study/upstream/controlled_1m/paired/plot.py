"""Build-level contrasts. No interpolation. Table values and points are in percentage points."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
d=Path(__file__).resolve().parent
t=d/'tables'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'replication1m','axes.linewidth':0.6})
with (t/'intervals_pp.csv').open() as f:
    data={(r['arm'],r['basis']):r for r in csv.DictReader(f) if r['metric']=='full'}
seeds=['s11','s23','s37']
sections=[('a   Fixed search parameters',[(a,'fixed',n) for a,n in zip('ABCDE',['A   Mixed, ordered, 16/40','B   FP32, ordered, 16/40','C   FP32, shuffled, 16/40','D   FP32, shuffled, 16/200','E   FP32, shuffled, 32/200'])]),
          ('b   Calibration bands',[(a,k,a+'   '+label) for a in 'DE' for k,label in [('low','90–93%'),('mid','94–96%'),('high','96.5–98.5%')]])]
fig=plt.figure(figsize=(6.25,4.1))
fig.text(.018,.957,'Complete evidence coverage after two hops',weight='bold',fontsize=10.5)
fig.text(.018,.913,'HNSW minus refined IVF-PQ, percentage points on 2,000 HotpotQA questions',fontsize=8.4)
axes=[]
mx=max(abs(float(data[a,k][s])) for _,rows in sections for a,k,_ in rows for s in seeds if data[a,k][s]!='NA')
limit=max(8,2*(1+int(mx/2)))
for z,(title,items) in enumerate(sections):
    n=len(items)
    ax=fig.add_axes([.32,[.559,.135][z],.372,.054*n])
    axes.append(ax)
    ax.set(xlim=(-limit,limit),ylim=(n-.5,-.5))
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MultipleLocator(4))
    ax.grid(axis='x',color='.84',lw=.55,zorder=0)
    ax.axvline(0,color='black',lw=.8,zorder=2)
    ax.spines[['left','right','top']].set_visible(False)
    ax.tick_params(axis='x',length=2,pad=2,labelsize=7.4)
    ytop=ax.get_position().y1+.013
    fig.text(.018,ytop,title,fontsize=8.2,weight='bold')
    for i,s in enumerate(seeds):
        x=[.755,.853,.951][i]
        marker=['o','s','^'][i]
        face=['white','black','0.55'][i]
        fig.add_artist(Line2D([x-.023],[ytop+.01],transform=fig.transFigure,marker=marker,markerfacecolor=face,markeredgewidth=.75,markeredgecolor='black',ms=4,ls='none'))
        fig.text(x-.003,ytop,s[1:],weight='bold',fontsize=7.7)
        for j,(a,k,label) in enumerate(items):
            val=data[a,k][s]
            y=ax.get_position().y1-(j+.5)*.054
            if i==0:fig.text(.018,y,label,va='center',fontsize=7.65)
            if val!='NA':
                ax.plot(float(val),j+(i-1)*.245,marker,ms=3.7,markerfacecolor=face,markeredgecolor='black',markeredgewidth=.7,zorder=3)
                txt=f'{float(val):+.2f}'.replace('-','−')
            else:txt='NA'
            fig.text(x,y,txt,ha='center',va='center',fontsize=7.6)
    if z:ax.axhline(2.5,color='.79',lw=.5)
fig.text(.018,.045,'Fixed settings use H256 and P24×100. Each band uses calibration only (358 questions).',fontsize=7.4)
fig.text(.018,.011,'Columns identify build seeds. NA indicates no eligible pair. Negative values favor refined IVF-PQ.',fontsize=7.4)
for ext in ['svg','pdf','png']:
    fig.savefig(t/('contrasts.'+ext),dpi=600,metadata={'Date':None} if ext=='svg' else {'CreationDate':None} if ext=='pdf' else None)
fig.savefig(t/'preview.png',dpi=180)

