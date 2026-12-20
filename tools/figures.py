"""Draw manuscript Figures 2–5 from the frozen observations. No fitting or replay."""
import argparse,csv,math
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'checks'
INK='#132F49'
DARK='#40596D'
TEAL='#007674'
RUST='#B54713'
BLUE='#225EA1'
LIGHT='#D5E0E6'
PALE='#EFF5F7'
WHITE='#FFFFFF'
styles={'HNSW':('o',TEAL,TEAL),'PQ':('s',RUST,WHITE),
        'Merge':('^',INK,INK),'HigherScore':('D','#705395',WHITE)}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.edgecolor':DARK,
    'axes.labelcolor':INK,'xtick.color':DARK,'ytick.color':DARK,'text.color':INK,
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'ann-ranks',
    'axes.linewidth':.62,'axes.spines.right':False,'axes.spines.top':False,
    'xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':2.2,'ytick.major.size':2.2,
    'xtick.major.width':.6,'ytick.major.width':.6,'lines.solid_capstyle':'butt'})
def rows(n):
    with (C/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sign(n,places=2):
    x=Decimal(str(n)).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
    return format(x,'+f').replace('-','−')
def save(f,name):
    f.canvas.draw()
    for tx in f.findobj(mpl.text.Text):
        if not tx.get_text().strip() or not tx.get_visible():continue
        b=tx.get_window_extent()
        if b.width and b.height and (b.x0<-.5 or b.y0<-.5 or b.x1>f.bbox.x1+.5 or b.y1>f.bbox.y1+.5):
            raise ValueError((name,tx.get_text(),b.bounds,f.bbox.bounds))
    for ext in ['pdf','svg','png']:
        f.savefig(out/(name+'.'+ext),dpi=600,metadata={'Date':None} if ext=='svg' else {'CreationDate':None} if ext=='pdf' else None)
    f.savefig(out/(name+'_preview.png'),dpi=190)
    print('Rendered',name)
    plt.close(f)
def contrasts():
    data={(r['arm'],r['basis']):r for r in rows('intervals_pp.csv') if r['metric']=='full'}
    f=plt.figure(figsize=(7,3.87))
    ax=f.add_axes([0,0,1,1])
    ax.set(xlim=(0,504),ylim=(278,0))
    ax.axis('off')
    def t(x,y,z,sz=8.7,b=False,a='left',col=INK):
        ax.text(x,y,z,ha=a,va='center',fontsize=sz,weight='bold' if b else 'normal',color=col)
    def m(i,x,y):
        border=[INK,TEAL,RUST][i]
        ax.plot(x,y,['o','s','^'][i],ms=3.8,mfc=[WHITE,TEAL,RUST][i],mec=border,mew=.85,zorder=4)
    def xpos(v):return 249+11.5*v
    cols=[383,432,480]
    def block(y,title,records):
        t(3,y,title,9.2,True)
        t(249,y,'Coverage, H − P (pp)',8.6,True,'center')
        for i,x in enumerate(cols):
            m(i,x-11,y);t(x+4,y,[11,23,37][i],8.6,True,'center')
        ax.hlines(y+8,2,501,color=INK,lw=.85)
        end=y+8+len(records)*17
        for j,(a,key,label) in enumerate(records):
            yc=y+16.5+j*17
            hi=a=='E' and key in ('fixed','high')
            if hi:ax.add_patch(Rectangle((2,yc-8.4),499,16.8,fc='#E4F2F0',ec='none',zorder=-2))
            elif j%2==1:ax.add_patch(Rectangle((2,yc-8.4),499,16.8,fc=PALE,ec='none',zorder=-2))
            t(5,yc,a,8.6,True);t(22,yc,label,8.35,hi)
            row=data[a,key]
            for i,k in enumerate(['s11','s23','s37']):
                raw=row[k]
                if raw!='NA':m(i,xpos(float(raw)),yc+(i-1)*4.4)
                t(cols[i],yc,sign(raw) if raw!='NA' else 'NA',8.6,hi,'center',INK if raw!='NA' else DARK)
            if key=='high' and a=='D':ax.hlines(yc+8.5,2,501,color='#91A8B5',lw=.65)
        for v in [-8,-4,0,4,8]:
            x=xpos(v)
            ax.vlines(x,y+8,end,lw=.88 if not v else .52,color=INK if not v else '#BCCDD6',zorder=1)
            t(x,end+8,sign(v,0) if v else '0',8,False,'center',DARK)
        ax.hlines(end,2,501,color=DARK,lw=.55)
    block(9,'(a) Fixed search',[(a,'fixed',n) for a,n in zip('ABCDE',['Mixed, ordered, 16/40','FP32, ordered, 16/40','FP32, shuffled, 16/40','FP32, shuffled, 16/200','FP32, shuffled, 32/200'])])
    block(133,'(b) Recall@5 bands',[(a,k,n) for a in 'DE' for k,n in [('low','90–93%'),('mid','94–96%'),('high','96.5–98.5%')]])
    t(3,268,'Negative values favor refined IVF-PQ. Positive values favor HNSW.',8.3,False,'left',DARK)
    save(f,'contrasts')

def intervention():
    d=rows('intervals.csv')
    f=plt.figure(figsize=(7,2.36))
    titles=['(a) Original, 800','(b) Additional, 400','(c) 2Wiki, 1,204']
    for i,pool in enumerate(['orig','extra','2Wiki']):
        ax=f.add_axes([.147+i*.292,.22,.248,.625])
        ax.set_title(titles[i],fontsize=9.1,fontweight='bold',pad=6)
        ax.set(xlim=(-8.3,8.3) if i<2 else (-.8,22.6),ylim=(-.44,2.68))
        ax.set_xticks([-8,-4,0,4,8] if i<2 else [0,5,10,15,20])
        ax.set_yticks([2,1,0],['Native','Restore-1','Restore 2–5'] if not i else [])
        ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=5,labelsize=8.7,colors=INK)
        ax.grid(axis='x',color=LIGHT,lw=.55);ax.axvline(0,lw=.85,c=DARK)
        for j,key in enumerate(['native','rank1','rank2to5']):
            r=next(r for r in d if r['pool']==pool and r['contrast']==key)
            # Archived contrasts are P minus H. Both bounds change sign and swap places.
            x,lo,hi=[-float(r[k]) for k in ('diff','hi','lo')]
            assert lo<=x<=hi and abs(x-(int(r['H'])-int(r['P']))*100/int(r['n']))<.00001
            y=2-j
            col=[INK,TEAL,DARK][j]
            ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=['o','D','s'][j],capsize=2.7,ms=5.2,
                        color=col,mfc=WHITE if j==2 else col,elinewidth=1.4 if j==1 else 1.05,mew=1,zorder=4)
            ax.text(x,y+.18,sign(x,3 if pool=='orig' else 2),va='bottom',ha='center',
                    fontsize=8.6,weight='bold' if j==1 else 'normal',color=col,bbox=dict(fc=WHITE,ec='none',pad=.35))
    f.text(.56,.019,'Complete coverage, H − P (percentage points)',ha='center',va='bottom',fontsize=8.7)
    save(f,'rank_effect')

def ranks():
    r=[q for q in rows('positions.csv') if (q['arm'],q['basis'],q['pool'])==('E','high','holdout')]
    n=[]; delta=[]
    for k in range(1,6):
        u=[q for q in r if int(q['rank'])==k]
        assert len(u)==3 and {q['seed'] for q in u}=={'11','23','37'} and {q['n'] for q in u}=={'2000'}
        assert len({q['annotated'] for q in u})==1
        n.append(int(u[0]['annotated']))
        delta.append(sum(int(q['H_only'])-int(q['P_only']) for q in u))
    assert n==[1661,775,257,133,94] and delta==[-92,9,60,39,63] and sum(delta)==79
    f=plt.figure(figsize=(7,2.08))
    for i,title in enumerate(['(a) Support rate at each rank','(b) Net hits by rank, H − P']):
        ax=f.add_axes([.095 if not i else .547,.165,.357 if not i else .438,.675])
        ax.set(xlim=(0,102) if i==0 else (-126,92),ylim=(4.55,-.55))
        ax.set_title(title,loc='left',fontsize=9.3,weight='bold',pad=8)
        ax.set_xticks([0,25,50,75,100] if not i else [-100,-50,0,50])
        if not i:ax.set_xticklabels([str(k)+'%' for k in [0,25,50,75,100]])
        ax.set_yticks(range(5),['Rank '+str(k) for k in range(1,6)] if not i else [])
        ax.tick_params(axis='y',length=0,labelsize=8.5,pad=5,colors=INK)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x',lw=.58,color=LIGHT)
        ax.axvline(0,color=DARK,lw=.9)
        for j,val in enumerate(delta if i else [k/20 for k in n]):
            color=(TEAL if val>0 else RUST) if i else INK
            ax.barh(j,val,height=.57,color=color,zorder=3)
            st=sign(val,0) if i else str((Decimal(n[j])/20).quantize(Decimal('.1'),rounding=ROUND_HALF_UP))+'%'
            ax.text(val+(3 if i else 2)*(1 if val>0 else -1),j,st,va='center',ha='left' if val>0 else 'right',
                fontsize=8.75,weight='bold' if j==0 else 'normal',color=color,bbox=dict(fc=WHITE,ec='none',pad=.1))
    save(f,'ranks')

def service():
    d=rows('scnet8/summary/frontier.csv')
    f,axes=plt.subplots(2,2,sharey=True,figsize=(7,5.77))
    f.subplots_adjust(left=.091,right=.982,bottom=.311,top=.891,hspace=.61,wspace=.135)
    labels=['HNSW','Refined IVF-PQ','Merge','HigherScore']
    legend=[Line2D([],[],ls='none',marker=m,ms=5.4,mec=c,mfc=bg,mew=1,label=name)
            for (m,c,bg),name in zip(styles.values(),labels)]
    legend+=[Line2D([],[],color=DARK,lw=1.1,label='Frontier'),
             Line2D([],[],marker='o',ls='none',ms=8,mec=DARK,mfc='none',mew=.65,label='Split')]
    f.legend(handles=legend,ncol=6,loc='upper center',bbox_to_anchor=(.5,1.005),frameon=False,handletextpad=.38,
             columnspacing=1.48,handlelength=1.27,fontsize=8.5)
    panels=[('r5_pct',1,'(a) Neighbor overlap','Recall@5 (%)',(69.7,101.3),[70,75,80,85,90,95,100]),
            ('p95_ms',1,'(b) Latency, one worker','End-to-end P95 (ms, log scale)',(1.72,21),[2,3,4,6,10,15,20]),
            ('qps',8,'(c) Throughput, eight workers','Queries per second',(0,5350),[0,1000,2000,3000,4000,5000]),
            ('sampled_pss_MiB',1,'(d) Memory, one worker','Sampled group PSS (MiB)',(1772,2110),[1800,1900,2000,2100])]
    for i,(ax,(key,w,title,unit,limits,ticks)) in enumerate(zip(axes.flat,panels)):
        pts=[r for r in d if r['axis']==key and int(r['workers'])==w]
        assert len(pts)==(33 if w==1 else 39)
        assert all(int(r['seed'])==11 and r['pool']=='holdout' and int(r['queries'])==2000 and
                   math.isclose(float(r['coverage_pct']),int(r['full'])/20) for r in pts)
        assert len({(r['setting'],r['mode']) for r in pts})==len(pts)
        def xy(r):return float(r[key]),float(r['coverage_pct'])
        front=sorted({xy(r) for r in pts if int(r['frontier'])})
        maximize=key in ('qps','r5_pct')
        ax.step(*zip(*front),where='pre' if maximize else 'post',color=DARK,lw=1.05,zorder=2)
        for r in pts:
            x,y=xy(r)
            assert limits[0]<x<limits[1] and 42<y<78.8
            m,c,bg=styles[r['family']]
            if r['mode']=='split':
                ax.plot(x,y,'o',ms=8.0,mfc='none',mec=DARK,mew=.6,zorder=3)
            ax.plot(x,y,m,ms=3.9,mfc=bg,mec=c,mew=.9,zorder=4 if r['family']=='HNSW' else 5)
        if key=='p95_ms':
            ax.set_xscale('log')
            ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xlim=limits,ylim=(42,78.8))
        ax.set_xticks(ticks,[f'{t:,}' for t in ticks])
        ax.set_yticks([45,50,55,60,65,70,75])
        ax.set_axisbelow(True);ax.grid(axis='y',color=LIGHT,lw=.49)
        ax.tick_params(pad=2)
        ax.set_title(title,loc='left',fontsize=9.5,weight='bold',pad=5)
        ax.set_xlabel(unit,labelpad=2.9,fontsize=8.6)
        if i%2==0:ax.set_ylabel('Complete coverage (%)',labelpad=3.1,fontsize=8.5)
    # For the dense high-recall clusters give numerical coordinates, without jitter.
    ax=f.add_axes([.018,.01,.968,.198])
    ax.set(xlim=(0,500),ylim=(5.1,-.12));ax.axis('off')
    cols=[27,157,240,308,404,491]
    for j,tx in enumerate(['Setting','Recall@5 (%)','Coverage (%)','P95 (ms)','8-worker QPS','PSS (MiB)']):
        ax.text(cols[j],.37,tx,ha='left' if not j else 'right',va='center',fontsize=8.5,weight='bold')
    ax.hlines([-.1,.90,5],2,498,lw=[.85,.55,.85],color=[INK,DARK,INK])
    for k,(setting,short) in enumerate([('E256','E256'),('P128x400','P128×400'),('P48x200','P48×200'),('M_C256_P24x100','Fixed merge')]):
        def choose(axis,w):
            matches=[r for r in d if r['setting']==setting and r['mode']=='serial' and r['axis']==axis and int(r['workers'])==w]
            assert len(matches)==1
            return matches[0]
        r=choose('p95_ms',1)
        q=choose('qps',8)
        assert r['full']==q['full'] and r['r5_pct']==q['r5_pct']
        cy=k+1.43
        if k%2==0:ax.add_patch(Rectangle((2,cy-.49),496,.98,fc=PALE,ec='none',zorder=-1))
        m,c,bg=styles[r['family']]
        ax.plot(14,cy,m,ms=5,mfc=bg,mec=c,mew=1)
        metrics=[short,format(float(r['r5_pct']),'.2f'),format(float(r['coverage_pct']),'.2f'),
            format(float(r['p95_ms']),'.3f'),format(float(q['qps']),',.0f'),format(float(r['sampled_pss_MiB']),',.0f')]
        for j,v in enumerate(metrics):
            ax.text(cols[j],cy,v,ha='left' if not j else 'right',va='center',fontsize=8.55)
    save(f,'fig5')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'work'/'rendered')
    out=ap.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    contrasts()
    intervention()
    ranks()
    service()
