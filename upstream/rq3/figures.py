"""Regenerate Figure 5 and concurrency panels from auditable tables."""
from pathlib import Path
import sys, csv, json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,ScalarFormatter
out=Path(sys.argv[1]).resolve()
t=out/'summary'
m=json.loads((t/'audit.json').read_text())
pilot=m['profile']=='local'
def read(n):
    with (t/(n+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
front=read('frontier')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.8,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'rq3-control','axes.linewidth':.65})
styles={'HNSW':('o','white'),'PQ':('s','#515151'),'Merge':('^','black'),'HigherScore':('D','white')}
labels={'HNSW':'HNSW','PQ':'Refined PQ','Merge':'Merge','HigherScore':'Higher score'}
def draw(ax,axis,w,title):
    pts=[r for r in front if r['axis']==axis and int(r['workers'])==w]
    assert len(pts)==(33 if w==1 else 39)
    for r in pts:
        x=float(r[axis]);y=float(r['coverage_pct'])
        marker,fc=styles[r['family']]
        ax.plot(x,y,marker,ms=4.0,mfc=fc,mec='k',mew=.65,zorder=4)
        if r['mode']=='split':ax.plot(x,y,'o',ms=7,mec='.46',mew=.5,mfc='none',zorder=2)
    strong=sorted({(float(r[axis]),float(r['coverage_pct'])) for r in pts if int(r['frontier'])})
    xs,ys=zip(*strong)
    ax.step(xs,ys,where='pre' if axis in ('r5_pct','qps') else 'post',lw=1.,color='.24',zorder=3)
    ax.set_title(title,loc='left',fontsize=8.1,weight='bold',pad=5)
    ax.spines[['right','top']].set_visible(False)
    ax.tick_params(length=2,pad=2,labelsize=7.3)
    ax.set_xlabel(dict(r5_pct='Recall@5 (%)',p95_ms='End-to-end P95 (ms)',qps='Queries per second',sampled_pss_MiB='Sampled group PSS (MiB)')[axis],labelpad=2)
    if axis=='p95_ms':
        import math
        vals=[float(r[axis]) for r in pts]
        lo=min(vals);hi=max(vals)
        if hi/lo>=7:
            ax.set_xscale('log')
            ticks=[j*10.**i for i in range(-3,5) for j in (1,2,5) if .94*lo<=j*10.**i<=1.08*hi]
            ax.set_xticks(ticks,[f'{x:g}' for x in ticks])
            ax.set_xticks([],minor=True)
        else:ax.xaxis.set_major_locator(MaxNLocator(5))
    else:ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5));ax.grid(axis='y',color='.89',lw=.5)
    ax.margins(.085,.1)
def figure(name,heading,panels):
    fig,axes=plt.subplots(2,2,figsize=(6.26,5.48),sharey=True)
    fig.subplots_adjust(left=.093,right=.977,top=.80,bottom=.147,wspace=.16,hspace=.50)
    fig.text(.02,.955,heading,weight='bold',fontsize=10.8)
    fig.text(.02,.912,('WSL2 fork pilot   /   ' if pilot else 'Linux fork service   /   ')+'1M passages   /   2,000 HotpotQA queries   /   build seed 11',fontsize=8.2)
    handles=[Line2D([0],[0],marker=mrk,mfc=face,mec='k',ms=4.4,ls='none',label=labels[k]) for k,(mrk,face) in styles.items()]
    handles.append(Line2D([0],[0],color='.24',lw=1.,label='Frontier'))
    fig.legend(handles=handles,ncol=5,frameon=False,loc='upper left',bbox_to_anchor=(.015,.902),columnspacing=1.4,handlelength=1.4)
    for ax,items in zip(axes.flat,panels):draw(ax,*items)
    for ax in axes[:,0]:ax.set_ylabel('Complete coverage (%)',labelpad=2)
    fig.text(.025,.053,'Each marker is a measured setting. An outer ring denotes parallel branches within the worker budget.',fontsize=7.1)
    fig.text(.025,.023,'Step lines show nondominated settings. Flat is tabulated separately. Measurements exclude encoding and generation.',fontsize=6.85)
    for ext in ('pdf','png','svg'):
        fig.savefig(t/f'{name}.{ext}',dpi=600,metadata={'Date':None} if ext=='svg' else {'CreationDate':None} if ext=='pdf' else None)
    fig.savefig(t/f'{name}_preview.png',dpi=175)
    plt.close(fig)
figure('fig5','Retrieval quality and system cost',[('r5_pct',1,'a   Neighbor overlap'),('p95_ms',1,'b   Latency, one worker'),('qps',16,'c   Throughput, 16 workers'),('sampled_pss_MiB',1,'d   Shared memory, one worker')])
figure('throughput','Throughput at fixed worker budgets',[('qps',w,f'{letter}   {w} worker'+('s' if w>1 else '')) for w,letter in zip([1,4,8,16],'abcd')])

