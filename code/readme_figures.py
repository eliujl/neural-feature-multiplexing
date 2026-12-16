"""Rebuild the continuous plots and both setup diagrams from saved data. No training or GPU.

Run with Python, NumPy and Matplotlib. The companion score_diagnostics.py repeats
the binned error calculation. All confidence-map statistics are integrated
here, independently of the grid used to draw the picture.
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
INK, MUTED, FAINT = '#132d40','#445d6d','#d8e2e8'
BLUE, PURPLE, GREEN, ORANGE = '#1269a3','#7950a5','#08796b','#c45413'
DESIGNS = ('tms','equal','ratio2','main','refined')
C = dict(zip(DESIGNS,[BLUE,PURPLE,'#9e7831',ORANGE,'#006957']))
LAB = ['TMS baseline','Equal norms','Norm cap 2×','Original Powell','Powell + BP']
MARK = ['o','^','D','s','P']
FULL_BP = '#C2187A'   # Full-posterior BP, five features only
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':12.5,'text.color':INK,
    'axes.labelcolor':MUTED,'axes.titlecolor':INK,'axes.edgecolor':FAINT,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'xtick.color':MUTED,'ytick.color':MUTED,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.labelsize':11,'ytick.labelsize':11,
    'legend.frameon':False, 'axes.unicode_minus':True, 'savefig.facecolor':'white'})


def read(name):
    with (DATA/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def data(name):
    return [r for r in read(name) if float(r['sd'])==.01]


FROZEN=data('frozen_22ed2c2.csv')
NOISE=read('diagnostics/noise.csv')
FIXED=read('diagnostics/fixed.csv')
COUNTS=read('diagnostics/by_count.csv')


def mat(L,design):
    if design=='refined':
        tag='expanded' if L==5 else 'original'
        runs=[v for v in read('refinement/candidates.csv') if int(v['L'])==L and v['start']==tag]
        r=min(runs,key=lambda v:float(v['validation_D']))
    else:
        r,=[r for r in FROZEN if int(r['L'])==L and r['start']==design]
    w=np.array([[float(r[f'w{i}_{j}']) for j in range(1,L+1)] for i in (1,2)])
    norms=np.linalg.norm(w,axis=0)
    p=.05
    power=((p/3-p*p/4)*np.sum(w*w)+p*p/4*np.sum(w.sum(1)**2))/2
    np.testing.assert_allclose([power,norms.max()/norms.min()],[1,float(r['ratio'])],rtol=1e-10)
    return w


def score(L,design,dec='pairs'):
    if dec=='pairs':
        r,=[r for r in NOISE if int(r['L'])==L and r['design']==design and float(r['sd'])==.01]
    else:
        assert L==5
        r,=[r for r in FIXED if r['decoder']==dec and r['design']==design]
    return float(r['D'])


def ratio(w):
    lengths=np.linalg.norm(w,axis=0)
    return lengths.max()/lengths.min()


def page(h,title,sub):
    fig=plt.figure(figsize=(12,h))
    fig.text(.034,1-.16/h,title,size=20,weight='bold',va='top')
    fig.text(.035,1-.57/h,sub,size=12.3,va='top',color=MUTED)
    return fig


def label(fig,x,y,s,**kw):
    opt={'ha':'center','va':'center','fontsize':12}
    opt.update(kw)
    return fig.text(x,y,s,**opt)


def arrows(ax,w,col,lim):
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xticks=[],yticks=[])
    ax.set_aspect('equal')
    ax.axhline(0,color=FAINT,lw=.85,zorder=0)
    ax.axvline(0,color=FAINT,lw=.85,zorder=0)
    for i in np.argsort(-np.linalg.norm(w,axis=0)):
        v=w[:,i]
        ax.plot([0,v[0]],[0,v[1]],color=col,lw=2,solid_capstyle='round')
        ax.plot(*v,'o',ms=7.7,mec='white',mew=1.1,mfc=col,zorder=4)
    ax.plot(0,0,'o',ms=4.8,mec='white',mew=.8,mfc=INK,zorder=5)


UNTIED_LONG=read('untied_120k.csv')


def untied_long():
    """The 120,000-step untied runs: mean D, and the run closest to that mean for the arrow panel."""
    D=np.array([float(r['D']) for r in UNTIED_LONG])
    r=UNTIED_LONG[int(np.argmin(abs(D-D.mean())))]
    w=np.array([[float(r[f'w{i}_{j}']) for j in range(1,6)] for i in (1,2)])
    p=.05
    power=((p/3-p*p/4)*np.sum(w*w)+p*p/4*np.sum(w.sum(1)**2))/2
    np.testing.assert_allclose([power,ratio(w)],[1,float(r['ratio'])],rtol=1e-8)
    return D.mean(),w


def bias_and_geometry():
    """Two five-run tests, scored on the same held-out sample."""
    dark='#132f44'; muted='#496275'; blue='#155fa7'; rust='#ae5028'; green='#007366'; grid='#d9e2e8'
    fig=plt.figure(figsize=(13.2,5.8),facecolor='white')
    def txt(x,y,v,size=12,col=dark,b=False):
        fig.text(x,y,v,va='center',ha='left',size=size,color=col,weight='bold' if b else 'normal')
    txt(.035,.923,'What backpropagation learns on a pentagon',23,b=True)
    txt(.036,.848,'Five features in two dimensions    ·    5% activity    ·    Noise SD 0.01    ·    Five paired runs    ·    Lower normalized error D is better',11.7,muted)
    txt(.036,.735,'1   A shared bias captures nearly all the gain',14,b=True)
    txt(.536,.735,'2   The untied model leaves the pentagon',13.4,b=True)
    txt(.036,.674,'Frozen TMS baseline, 6,000 steps from zero bias',11.3,muted)
    txt(.536,.674,'Both models start at the optimized regular pentagon',11.3,muted)
    a=fig.add_axes([.172,.215,.299,.375]);b=fig.add_axes([.584,.215,.363,.375])
    for ax in (a,b):
        ax.set_axisbelow(True);ax.tick_params(length=0,pad=7,labelsize=10.8,colors=muted)
    a.grid(axis='x',color=grid,lw=.85)
    a.set_xlim(0,.234);a.set_ylim(-.45,2.45)
    a.set_xticks(np.arange(0,.21,.05))
    a.set_yticks([2,1,0],['Fixed at zero','One learned bias','Five learned biases'])
    a.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    records=read('pentagon/fixed_bias.csv')
    for y,key,col in zip([2,1,0],['zero','shared','separate'],[rust,blue,green]):
        scores=[float(r['D']) for r in records if r['condition']==key]
        assert len(scores)==5
        x=np.mean(scores)
        a.barh(y,x,height=.43,color=col)
        a.text(x+.005,y,f'{x:.5f}',weight='bold',va='center',ha='left',color=col,fontsize=10.9)
    a.set_xlabel('Normalized error D',fontsize=11.1,color=muted,labelpad=9)
    b.grid(axis='y',color=grid,lw=.85)
    b.set_ylim(.049,.118);b.set_xlim(-300,19500);b.set_yticks(np.arange(.05,.111,.02));b.set_xticks([0,4000,8000,12000,16000],['0','4k','8k','12k','16k'])
    b.set_xlabel('Joint updates',fontsize=11.1,color=muted,labelpad=9)
    b.set_ylabel('Normalized error D',fontsize=11.1,color=muted,labelpad=8)
    rec=read('pentagon/joint_training.csv')
    for label,col,marker in [('Tied',blue,'o'),('Untied',green,'s')]:
        q=sorted((r for r in rec if r['arm']==label),key=lambda r:int(r['step']))
        steps=[int(r['step']) for r in q]
        vs=np.array([[float(r['rep'+str(i)]) for i in range(5)] for r in q])
        assert steps==[0,100,500,1000,2000,4000,8000,12000,16000]
        np.testing.assert_allclose(vs.mean(1),[float(r['D']) for r in q],rtol=0,atol=1e-11)
        b.fill_between(steps,vs.min(1),vs.max(1),color=col,alpha=.14,edgecolor='none')
        b.plot(steps,vs.mean(1),lw=2.65,marker=marker,ms=4.4,markevery=[0,3,4,5,6,7,8],color=col)
        b.text(16300,vs.mean(1)[-1],f'{label}\n{vs.mean(1)[-1]:.5f}',color=col,weight='bold',size=10.2,va='center')
    txt(.036,.047,'Both panels use the same 491,520 test draws. Lines show mean error at each checkpoint. Shading shows the range across five runs.',10.5,muted)
    return fig


def silent_outputs():
    """Separate the initialization effect from training time at fixed encoders."""
    raw=read('decoder_check/by_feature.csv')
    known={r['model']:float(r['D']) for r in read('decoder_check/continuation.csv') if r['sample']=='figure'}
    records=read('decoder_check/figure_learning.csv')
    T=[int(r['step']) for r in records if r['method']=='restart']
    for key in ('restart','bias0','retained'):
        assert T==[int(r['step']) for r in records if r['method']==key]
        for r in records:
            if r['method']==key and r['step'] in ('6000','120000'):
                np.testing.assert_allclose(float(r['D']),known[f"{key}_{int(r['step'])//1000}k"],atol=1e-10)
    brown='#AB4713'; green='#007867'; ink='#152F46'; muted='#455F72'; blue='#1B5596'
    fig=plt.figure(figsize=(12.5,5.65),facecolor='white')
    def txt(x,y,v,fs=12,c=ink,b=False,ha='left'):
        fig.text(x,y,v,fontsize=fs,weight='bold' if b else 'normal',color=c,ha=ha,va='center')
    txt(.035,.932,'Two silent outputs explain the large error after a restart',21,b=True)
    txt(.036,.85,'Five fixed encoders   ·   Untied ReLU   ·   Same training batches within each run   ·   Lower normalized error D is better',12,muted)
    a,b=fig.add_axes([.075,.235,.403,.425]),fig.add_axes([.565,.235,.402,.425])
    for ax in (a,b):
        for edge in ax.spines.values():edge.set_visible(False)
        ax.grid(axis='y',lw=.85,c='#D9E5E9');ax.set_axisbelow(True);ax.tick_params(length=0,labelcolor=muted,pad=7,labelsize=10.5)
    txt(.075,.741,'Error as decoder training continues',13.7,b=True)
    txt(.565,.741,'Error by feature after 6,000 steps',13.7,b=True)
    a.set(xscale='log',yscale='log',ylim=(.045,.75),xlim=(800,490000))
    a.set_xticks([1000,3000,6000,24000,120000],['1k','3k','6k','24k','120k'])
    a.set_yticks([.05,.1,.2,.4],['0.05','0.10','0.20','0.40'])
    a.xaxis.set_minor_locator(NullLocator());a.yaxis.set_minor_locator(NullLocator())
    for k,col,marker in [('restart',brown,'o'),('bias0',green,'s')]:
        y=[float(a0['D']) for a0 in records if a0['method']==k]
        a.plot(T,y,c=col,lw=2.5,marker=marker,ms=6)
        a.text(145000,y[-1],f'{y[-1]:.5f}',color=col,fontsize=10.4,weight='bold',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=2))
    a.axhline(known['joint_120k'],c=ink,ls=(0,(3,3)),lw=1.1,zorder=1)
    a.set_xlabel('Decoder updates  ·  Both axes use log scales',color=muted,fontsize=11,labelpad=10)
    b.set(xlim=(.45,5.55),ylim=(0,.224))
    b.set_xticks(range(1,6),['Shortest','2','3','4','Longest'])
    b.set_yticks([0,.05,.1,.15,.2],['0','0.05','0.10','0.15','0.20'])
    for j,(key,col) in enumerate([('restart_6k',brown),('bias0_6k',green)]):
        v=[np.mean([float(a0['D']) for a0 in raw if int(a0['rank'])==k and a0['model']==key]) for k in range(1,6)]
        np.testing.assert_allclose(sum(v),known[key],atol=1e-10)
        b.bar(np.arange(1,6)+(j-.5)*.35,v,width=.33,color=col)
        for k in [1,2]:
            b.text(k+(j-.5)*.35,v[k-1]+.005,f'{v[k-1]:.3f}',ha='center',va='bottom',fontsize=9.2,color=col,weight='bold')
    b.set_xlabel('Feature vector ranked by norm',fontsize=11,color=muted,labelpad=10)
    handles=[Line2D([],[],color=c,lw=2.3,marker=m,label=name) for c,m,name in [(brown,'o','New decoder, initial bias −0.05'),(green,'s','New decoder, initial bias 0')]]
    handles.append(Line2D([],[],color=ink,ls='--',label='Jointly trained decoder, D = 0.05411'))
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.505,.049),frameon=False,ncol=3,fontsize=11)
    return fig


def crossover():
    """Each column uses the same encoder(s) in all its rows."""
    def columns(row):
        return np.array([[float(row[f'w{i}_{j}']) for j in range(1,6)] for i in (1,2)])
    starts=[r for r in read('refinement/candidates.csv') if r['L']=='5' and r['start']=='expanded']
    base,=[r for r in starts if r['step']=='0']
    w=columns(base)
    warm,=[r for r in read('warm_start.csv') if r['policy']=='plus_exact']
    np.testing.assert_allclose(w,columns(warm),atol=1e-12,rtol=0)
    refined=columns(min(starts,key=lambda r:float(r['validation_D'])))
    full_bp,=[r for r in read('refinement/full_posterior_bp.csv') if r['stage']=='adjusted']
    W=[mat(5,'tms'),mat(5,'main'),refined,columns(full_bp),untied_long()[1]]
    d={(a['model'],a['decoder']):float(a['D']) for a in read('refinement/cross_models.csv')}
    for r in read('refinement/scores.csv'):
        if r['L']=='5' and r['model'] in ('tms','original','expanded','bp_expanded'):
            model='refined' if r['model']=='bp_expanded' else r['model']
            np.testing.assert_allclose(d[model,'pairs'],float(r['D']),atol=1e-12,rtol=0)
    palette=['#1260A2','#AF4B11','#006957',FULL_BP,'#8B467C']
    ink='#112C42'; muted='#435B70'
    # Keep the matrix proportional and reserve a left margin for the vertical title.
    fig=plt.figure(figsize=(14.15,8.15),facecolor='white')
    pad=1-13.3/14.15
    blue,green,mint='#1363A3','#006957','#C7EFDF'
    def fx(x):
        return pad+(1-pad)*x
    def txt(x,y,s,fs=12,c=ink,b=False,align='left',**kw):
        return fig.text(fx(x),y,s,fontsize=fs,color=c,weight='bold' if b else 'normal',ha=align,va='center',**kw)
    def rect(x,y,w,h,c):
        fig.add_artist(Rectangle((fx(x),y),w*(1-pad),h,fc=c,ec='none',transform=fig.transFigure,zorder=-2))
    def arrow(a,b,c):
        fig.add_artist(FancyArrowPatch(a,b,color=c,mutation_scale=18,lw=1.9,
                       arrowstyle='-|>',transform=fig.transFigure,shrinkA=0,shrinkB=0))
    # The two arrows follow the comparisons. A column fixes the encoder, a row the decoder.
    q1=fig.text(.039,.843,'Q1   Best decoder for each encoder',fontsize=17.5,weight='bold',
                ha='center',va='top',rotation=270,color=blue)
    q2=txt(.035,.945,'Q2   Best encoder for each decoder',17.5,green,True)
    renderer=fig.canvas.get_renderer()
    def bounds(t):
        return t.get_window_extent(renderer).transformed(fig.transFigure.inverted())
    arrow((.039,bounds(q1).y0-.041),(.039,.155),blue)
    arrow((bounds(q2).x1+.028,.945),(fx(.966),.945),green)
    txt(.035,.886,'Five features in two dimensions   ·   5% activity per feature   ·   Noise SD 0.01   ·   Lower normalized error D is better',13,muted)
    cx=np.linspace(.301,.901,5)
    model=['tms','original','refined','full_bp','untied_120k']
    labels=['TMS baseline','Original Powell','Powell + BP','Full-posterior BP','Trained with']
    sub=['Pentagon','Perturbed starts','Expanded search + BP','From TMS, κ-adjusted','untied ReLU']
    txt(.035,.811,'Encoder design',14,b=True)
    txt(.035,.718,'Each line is one\nfeature vector.\nAll five panels use\nthe same scale.',12,muted,linespacing=1.40)
    txt(.035,.546,'Norm ratio',12,b=True)
    for n,(x,w) in enumerate(zip(cx,W)):
        col=palette[n]
        txt(x,.812,labels[n],12.1,col,True,'center')
        txt(x,.777,sub[n],12 if n==4 else 10.8,col if n==4 else muted,n==4,'center')
        ax=fig.add_axes([fx(x-.065),.57,.13*(1-pad),.192])
        ax.set_aspect('equal'); ax.set_xlim(-8.9,8.9);ax.set_ylim(-8.9,8.9);ax.axis('off')
        ax.axhline(0,lw=.8,c='#DCE5EA');ax.axvline(0,lw=.8,c='#DCE5EA')
        for u,v in w.T:
            ax.plot([0,u],[0,v],lw=2.15,color=col,solid_capstyle='round')
        ax.scatter(*w,color=col,s=22,edgecolor='white',lw=.50,zorder=4)
        ax.scatter([0],[0],s=8,c=ink,zorder=6)
        norm_ratio=ratio(w)
        txt(x,.546,f'{norm_ratio:.2f}×',12,col,True,'center')
    rect(.034,.51,.932,.002,'#BDC9CE')
    decoders=[('tied','Tied ReLU'),('untied','Untied ReLU'),('mlp','MLP, 128 units'),
              ('pairs','Posterior mean (K ≤ 2)'),('full','Full posterior mean')]
    grid=np.array([[d[m,key] for m in model] for key,_ in decoders])
    col_best=grid==grid.min(axis=0,keepdims=True)
    row_best=grid==grid.min(axis=1,keepdims=True)
    def outline(x,y,w,h):
        fig.add_artist(Rectangle((fx(x),y),w*(1-pad),h,fc='none',ec=blue,lw=1.6,transform=fig.transFigure))
    txt(.035,.475,'Decoder on each frozen encoder',13,b=True)
    outline(.388,.462,.024,.026)
    txt(.421,.475,'Q1 ↓  Lowest in each column',11.9,blue,True)
    rect(.697,.462,.024,.026,mint)
    txt(.73,.475,'Q2 →  Lowest in each row',11.9,'#006957',True)
    for i,(_,caption) in enumerate(decoders):
        y=.420-i*.055
        if i%2==0:rect(.034,y-.026,.932,.052,'#F1F5F8')
        txt(.043,y,caption,12.6)
        for j,(x,v) in enumerate(zip(cx,grid[i])):
            down,across=col_best[i,j],row_best[i,j]
            if across:rect(x-.065,y-.026,.13,.052,mint)
            if down:outline(x-.065,y-.025,.13,.05)
            color='#04523F' if across else blue if down else ink
            txt(x,y,f'{v:.5f}',13.1,color,across or down,'center')
    rect(.034,.152,.932,.002,'#BDC9CE')
    txt(.035,.119,'Each neural row trains a new decoder for 6,000 steps per frozen encoder. ReLU biases start at zero. Posterior means need no training.',11.3,muted)
    rect(.034,.012,.932,.079,'#F7F0F6')
    txt(.045,.052,'Last column',12,palette[-1],True)
    txt(.183,.052,'Untied ReLU',11.7,ink,True)
    txt(.316,.052,'New decoder, 6,000 steps',11.5,ink)
    txt(.593,.052,f"{d[model[-1],'untied']:.5f}",12.5,palette[-1],True,'right')
    txt(.623,.052,'Kept after 120,000 joint steps',11.5,ink)
    txt(.955,.052,f"{d[model[-1],'untied_as_trained']:.5f}",12.5,palette[-1],True,'right')
    return fig


def refinement():
    fig=page(5.65,'Backpropagation from the two Powell winners',
             'Five features   ·   Posterior mean with K ≤ 2   ·   Expanded Powell also starts from saved TMS weights   ·   Three seeds')
    allrows=read('refinement/candidates.csv')
    positions=np.arange(5)
    steps=[0,128,512,1024,2048]
    for j,(tag,desc) in enumerate([('original','Original Powell'),('expanded','Expanded Powell')]):
        rows=[r for r in allrows if r['L']=='5' and r['start']==tag]
        ax=fig.add_axes([.096+.47*j,.238,.378,.505])
        ax.set(xlim=(-.17,4.20),ylim=(.00995,.01430))
        ax.set_xticks(positions,[f'{step:,}' for step in steps])
        ticks=np.arange(.010,.0141,.001)
        ax.set_yticks(ticks,[f'{t:.3f}' for t in ticks] if not j else ['']*len(ticks))
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=FAINT,lw=.8)
        if not j:ax.set_ylabel('Validation D',labelpad=6)
        ax.set_title(desc,pad=10,fontsize=14,weight='bold')
        initial,=[r for r in rows if r['step']=='0']
        best=min(rows,key=lambda r:float(r['validation_D']))
        for seed,color,marker in [(0,BLUE,'o'),(1,GREEN,'s'),(2,ORANGE,'^')]:
            series=[initial]+sorted([r for r in rows if r['step']!='0' and int(r['seed'])==seed],
                                    key=lambda r:int(r['step']))
            assert [int(r['step']) for r in series]==steps
            ax.plot(positions,[float(r['validation_D']) for r in series],color=color,
                    marker=marker,ms=6.5,lw=1.9,label=f'Seed {seed}')
        ax.scatter([0],[float(initial['validation_D'])],s=60,facecolor=INK,zorder=6)
        ax.scatter([steps.index(int(best['step']))],[float(best['validation_D'])],
                   s=146,facecolor='none',edgecolor=INK,lw=1.7,zorder=6,label='Selected')
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='center',bbox_to_anchor=(.5,.10),fontsize=11.7)
    label(fig,.5,.038,'Saved checkpoints, equally spaced here   ·   Labels show BP updates   ·   Step zero retains the Powell encoder',fontsize=11,color=MUTED)
    return fig


def gallery():
    fig=page(9.85,'How the feature vectors change',
             'One dot per feature at the tip of its vector. Within each row the scale is fixed. R is the largest norm divided by the smallest.')
    for j,d in enumerate(DESIGNS):
        x=.174+.181*j
        label(fig,x,.883,LAB[j],color=C[d],fontsize=12.6,weight='bold')
        for i,L in enumerate([4,5,6]):
            lim=max(np.linalg.norm(mat(L,n),axis=0).max() for n in DESIGNS)*1.08
            y=.741-.276*i
            if j==0:
                label(fig,.048,y+.012,str(L),weight='bold',fontsize=22)
                label(fig,.048,y-.021,'features',fontsize=10.8,color=MUTED)
            w=mat(L,d)
            arrows(fig.add_axes([x-.081,y-.106,.162,.212]),w,C[d],lim)
            label(fig,x,y-.124,f'R {ratio(w):.2f}×   ·   D {score(L,d):.4f}',fontsize=10.8)
    label(fig,.517,.019,'Posterior mean (K ≤ 2)   ·   Noise SD 0.01   ·   Powell + BP starts from the expanded search at five features only.',color=MUTED,fontsize=11.5)
    return fig


def breakdown():
    fig=page(5.15,'Where the reduction in error comes from',
             'Each bar sums to the Bayesian decoder’s D. Segments include the probability of each count. The scales differ.')
    colors=['#aebcc2','#2e7096','#d68128','#6e5195']
    fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,['None','One active','Two active','Three or more'])],
               loc='center',bbox_to_anchor=(.50,.776),ncol=4,columnspacing=2.4,handlelength=1.2)
    for i,L in enumerate([4,5,6]):
        ax=fig.add_axes([.058+i*.324,.179,.266,.435])
        totals=[]
        for j,d in enumerate(DESIGNS):
            v=np.zeros(4)
            for r in COUNTS:
                if int(r['L'])==L and r['design']==d:
                    v[min(3,int(r['K']))]+=float(r['contribution'])
            np.testing.assert_allclose(v.sum(),score(L,d),rtol=1e-9)
            totals.append(v)
        totals=np.array(totals)
        ymax=[.03,.05,.09][i]
        ticks=[[0,.01,.02],[0,.02,.04],[0,.03,.06]][i]
        ax.set(ylim=(0,ymax),xlim=(-.55,4.55))
        ax.set_yticks(ticks,[f'{x:.2f}' if x else '0' for x in ticks])
        ax.set_xticks(range(5),['TMS\nbaseline','Equal','2×','Original\nPowell','Powell\n+ BP'],fontsize=9.5)
        ax.tick_params(axis='x',pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=FAINT)
        ax.set_title(f'{L} features',weight='bold',fontsize=14,pad=8)
        for k,c in enumerate(colors):
            ax.bar(range(5),totals[:,k],.69,bottom=totals[:,:k].sum(1),color=c)
        for j,v in enumerate(totals.sum(1)):
            ax.text(j,v+ymax*.027,f'{v:.4f}',ha='center',fontsize=9.5)
        if L==5:
            shares=[(totals[0,2]-v[2])/(totals[0]-v).sum() for v in totals[3:]]
            np.testing.assert_allclose(shares,[.970,.984],atol=.0005,rtol=0)
    label(fig,.5,.037,'Equal and 2× constrain the norm ratio. The last two bars leave it free. All four cap the leverage ratio at 16.',color=MUTED,fontsize=11.4)
    return fig


def noise():
    fig=page(5.5,'An encoder designed for low noise can lose at higher noise',
             'Bayesian decoder with known test noise. Encoders stay fixed. Dotted lines mark the design noise SD of 0.01.')
    handles=[Line2D([],[],color=C[d],marker=m,label=s,lw=2,ls='--' if d=='main' else '-') for d,m,s in zip(DESIGNS,MARK,LAB)]
    handles.append(Line2D([],[],color=FULL_BP,marker='*',ms=10,label='Full-posterior BP (five features)',lw=2))
    fig.legend(handles=handles,ncol=6,loc='center',bbox_to_anchor=(.504,.773),columnspacing=1.0,handlelength=1.3,fontsize=10.6)
    for i,L in enumerate((4,5,6)):
        ax=fig.add_axes([.074+.313*i,.182,.272,.45])
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set(xlim=(.00077,.39),ylim=(.0023,.47))
        ax.set_title(f'{L} features',fontsize=14,weight='bold',pad=8)
        ax.set_xticks([.001,.01,.1,.3],['.001','.01','.10','.30'])
        ax.set_yticks([.003,.01,.03,.1,.3],['.003','.01','.03','.10','.30'] if not i else ['']*5)
        if not i:ax.set_ylabel('Error D')
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis='y',color=FAINT)
        ax.axvline(.01,ls=':',lw=1.7,color=MUTED)
        for j,d in enumerate(DESIGNS):
            values=sorted([q for q in NOISE if int(q['L'])==L and q['design']==d],key=lambda q:float(q['sd']))
            x,y,lo,hi=np.array([[float(v[t]) for t in ('sd','D','lo','hi')] for v in values]).T
            assert len(x)==8
            assert np.min(lo)>.0023 and np.max(hi)<.47
            ax.fill_between(x,lo,hi,color=C[d],alpha=.14,lw=0)
            ax.plot(x,y,color=C[d],marker=MARK[j],ms=6 if j!=3 else 8,mec='white',mew=.55,lw=2,ls='--' if d=='main' else '-',zorder=5 if j==0 else 3)
        if L==5:
            values=sorted([q for q in NOISE if int(q['L'])==5 and q['design']=='full_bp'],key=lambda q:float(q['sd']))
            x,y,lo,hi=np.array([[float(v[t]) for t in ('sd','D','lo','hi')] for v in values]).T
            assert len(x)==8
            ax.fill_between(x,lo,hi,color=FULL_BP,alpha=.14,lw=0)
            ax.plot(x,y,color=FULL_BP,marker='*',ms=10,mec='white',mew=.55,lw=2,zorder=4)
    label(fig,.52,.055,'Test noise SD   ·   Both axes use log scales   ·   95% test intervals are narrower than the markers',color=MUTED)
    return fig


def sweep(W):
    # For any pair, h has density 1/|det W_pair| on its parallelogram.
    # Between successive vertices and edge crossings each vertical interval
    # has affine height. One midpoint slice per interval integrates that height.
    pairs=list(combinations(range(W.shape[1]),2))
    dets=np.array([abs(np.linalg.det(W[:,p])) for p in pairs])
    assert np.min(dets)>1e-9
    vertices, lines=[],[]
    for k,(i,j) in enumerate(pairs):
        a,b=W[:,i],W[:,j]
        v=[np.zeros(2),a,a+b,b]
        vertices.extend(u[0] for u in v)
        for p,q in zip(v,v[1:]+v[:1]):
            if abs(p[0]-q[0])<1e-14:continue
            m=(q[1]-p[1])/(q[0]-p[0])
            lines.append((min(p[0],q[0]),max(p[0],q[0]),m,p[1]-m*p[0],k))
    for (l,r,m,b,i),(c,d,n,e,j) in combinations(lines,2):
        if i==j or abs(m-n)<1e-14: continue
        x=(e-b)/(m-n)
        if max(l,c)<x<min(r,d):vertices.append(x)
    grid=np.unique(vertices)
    area=np.zeros(len(pairs)+1)
    mass=area.copy()
    bayes=0.
    for a,b in zip(grid[:-1],grid[1:]):
        if b-a<1e-12:continue
        x=(a+b)/2
        heights=sorted((m*x+y,i) for l,r,m,y,i in lines if l<x<r)
        current=set()
        prev=0.
        for y,i in heights:
            if current:
                z=(y-prev)*(b-a)
                area[len(current)]+=z
                densities=[1/dets[j]/len(pairs) for j in current]
                mass[len(current)]+=z*sum(densities)
                bayes+=z*max(densities)
            current.symmetric_difference_update([i])
            prev=y
        assert not current
    np.testing.assert_allclose(mass.sum(),1,atol=1e-9,rtol=0)
    np.testing.assert_allclose(area@np.arange(len(area)),dets.sum(),atol=1e-8,rtol=0)
    random_guess=mass[1:]@(1/np.arange(1,len(mass)))
    return area[2:].sum()/area.sum(),area[3:].sum()/area.sum(),mass[2:].sum(),mass[3:].sum(),bayes,random_guess


def confidence():
    fig=page(8.05,'How often does one pair stand out?',
             'Exactly two active features, no noise. All ten pairs are equally likely before observing the two coordinates.')
    palette=['#d5e1e5','#37759c','#e7a04d','#653b78']
    fig.legend(handles=[Patch(color=c,label=v) for c,v in zip(palette,['One possible pair','Under 60%','60% to under 90%','90% or more'])],
               ncol=4,loc='center',bbox_to_anchor=(.50,.802),columnspacing=1.42,handlelength=1.12)
    label(fig,.5,.857,'Posterior probability of the most likely pair',weight='bold',fontsize=13)
    for j,d in enumerate(('tms','main','refined')):
        w=mat(5,d)
        _,_,overlap,_,acc,_=sweep(w)
        conditional=1-(1-acc)/overlap
        rates=[overlap,conditional,acc]
        assert [round(100*x,1) for x in rates]==[[69.1,44.9,61.9],[65.2,86.5,91.2],[62.3,93.6,96.0]][j]
        cx=.18+.32*j
        label(fig,cx,.727,['TMS baseline','Original Powell','Powell + BP'][j],color=C[d],weight='bold',fontsize=14.8)
        ax=fig.add_axes([cx-.15,.265,.30,.425])
        corners=np.column_stack([np.zeros(2),w]+[w[:,ij].sum(1) for ij in combinations(range(5),2)])
        center=(corners.min(1)+corners.max(1))/2
        span=np.array([17.6,16.9])
        assert (np.ptp(corners,axis=1)<span).all()
        x,y=[np.linspace(c-l/2,c+l/2,n) for c,l,n in zip(center,span,[1056,1014])]
        X,Y=x[None,:],y[:,None]
        den=np.zeros((len(y),len(x)))
        peak=np.zeros_like(den)
        count=np.zeros_like(den)
        for ij in combinations(range(5),2):
            M=w[:,ij]
            inv=np.linalg.inv(M)
            a=inv[0,0]*X+inv[0,1]*Y
            b=inv[1,0]*X+inv[1,1]*Y
            ok=(a>=0)&(a<=1)&(b>=0)&(b<=1)
            weight=ok/abs(np.linalg.det(M))
            den+=weight
            peak=np.maximum(peak,weight)
            count+=ok
        prob=peak/np.maximum(den,1e-30)
        cls=np.where(count==1,0,1+(prob>=.6).astype(int)+(prob>=.9).astype(int))
        ax.imshow(np.ma.masked_where(count==0,cls),origin='lower',extent=[x[0],x[-1],y[0],y[-1]],
                  interpolation='nearest',vmin=0,vmax=3,cmap=ListedColormap(palette))
        ax.set(xticks=[],yticks=[])
        for i,(desc,v) in enumerate(zip(['Several possible pairs','Correct if ambiguous','Correct overall'],rates)):
            yy=.219-i*.069
            label(fig,cx-.141,yy,desc,fontsize=11.8,ha='left',color=MUTED if i<2 else INK)
            label(fig,cx+.141,yy,f'{v:.1%}',ha='right',color=C[d],weight='bold',fontsize=13.5)
    label(fig,.5,.018,'Rates weight observations by their probability under the source. White regions are unreachable.',color=MUTED,fontsize=11)
    return fig


def smooth(v):
    # Separable Gaussian, SD 0.85 bins, truncated at three bins with reflecting boundaries.
    a=np.exp(-.5*(np.arange(-3,4)/.85)**2)
    a/=a.sum()
    for _ in range(2):
        pad=np.pad(v,((3,3),(0,0)),mode='symmetric')
        v=sum(q*pad[i:i+len(v),:] for i,q in enumerate(a)).T
    return v


def error_map():
    fig=page(7.25,'Where the remaining error occurs',
             'Five features  ·  638,976 shared test draws  ·  Noise SD 0.01  ·  The true active count is hidden')
    records=read('diagnostics/map_tied.csv')+read('diagnostics/map_pairs.csv')
    names=['TMS baseline','TMS baseline','Original Powell','Powell + BP']
    data=[]
    for j,(d,k) in enumerate([('tms','tied'),('tms','pairs'),('main','pairs'),('refined','pairs')]):
        n,m,c=np.zeros((3,88,88))
        for r in records:
            if (r['design'],r['decoder'])!=(d,k):continue
            u,v=int(r['y']),int(r['x'])
            n[u,v],m[u,v],c[u,v]=[float(r[key]) for key in ('draws','mass','contribution')]
        np.testing.assert_allclose([n.sum(),m.sum(),c.sum()],[638976,1,score(5,d,k)],rtol=0,atol=2e-8)
        if j==0:base_mass=m.copy()
        if j==1:np.testing.assert_array_equal(m,base_mass)
        cost=smooth(c)
        np.testing.assert_allclose(cost.sum(),c.sum(),rtol=0,atol=1e-13)
        risk=cost*.05/3/np.maximum(smooth(m),1e-25)
        risk[smooth(n)<1.5]=np.nan
        data.append([risk,cost])
        x=.149+.199*j
        label(fig,x,.844,names[j],weight='bold',color=C[d],fontsize=13.2)
        decoder='Tied ReLU' if k=='tied' else 'Bayesian'
        label(fig,x,.80,f'{decoder} · D {c.sum():.4f}',fontsize=11.3)
    for i,(title,desc,cmap,low,high) in enumerate([
            ('Local MSE','per feature','YlOrRd',-5,-1),
            ('Contribution','to total D','PuBu',-8,-4)]):
        base=.466-i*.338
        for j in range(4):
            ax=fig.add_axes([.055+.199*j,base,.188,.306])
            ax.set_facecolor('#f4f7f8')
            norm=LogNorm(10.**low,10.**high,clip=True)
            values=data[j][i]
            img=ax.imshow(np.ma.masked_where(values<10.**low,values),origin='lower',
                          extent=(-11,11,-11,11),norm=norm,cmap=cmap,interpolation='nearest')
            ax.set_xticks([-8,0,8])
            ax.set_yticks([-8,0,8])
            ax.tick_params(labelsize=10,labelleft=(j==0),labelbottom=(i==1))
            if j==0:ax.set_ylabel('h₂',rotation=0,labelpad=9,va='center')
            if i==1:ax.set_xlabel('h₁',labelpad=1.5)
        label(fig,.915,base+.263,title,weight='bold',fontsize=12)
        label(fig,.915,base+.232,desc,color=MUTED,fontsize=11)
        bar=fig.colorbar(img,cax=fig.add_axes([.869,base+.032,.016,.154]),ticks=10.**np.arange(low,high+1))
        bar.outline.set_visible(False)
        bar.ax.yaxis.set_minor_locator(NullLocator())
    label(fig,.50,.025,'Darker cells indicate larger errors within each row. Pale gray marks values below the scale or too few draws for a local mean.',
          fontsize=11.2,color=MUTED)
    return fig



def warm_start():
    fig=page(5.0,'Does starting Powell at the saved TMS weights help?',
             'Five features  ·  163,840 paired draws  ·  Noise SD 0.01  ·  Posterior mean (K ≤ 2)  ·  No BP refinement')
    records=read('warm_start.csv')
    for j,(key,title,col) in enumerate(zip(['frozen','original','plus_exact'],
            ['TMS baseline','Original Powell','Expanded Powell'],[BLUE,ORANGE,GREEN])):
        r,=[r for r in records if r['policy']==key]
        w=np.array([[float(r[f'w{i}_{k}']) for k in range(1,6)] for i in (1,2)])
        if j<2:np.testing.assert_allclose(w,mat(5,['tms','main'][j]),atol=1e-10)
        cx=.187+.313*j
        label(fig,cx,.778,title,fontsize=14,weight='bold',color=col)
        label(fig,cx,.715,['Frozen encoder','Perturbed starts','Also tries saved TMS weights'][j],fontsize=11.5,color=MUTED)
        arrows(fig.add_axes([cx-.12,.224,.24,.47]),w,col,9.0)
        label(fig,cx,.162,f"D = {float(r['D']):.5f}",color=col,weight='bold',fontsize=14)
        label(fig,cx,.086,f'Norm ratio {ratio(w):.2f}×',color=MUTED)
    return fig


def six_features():
    fig=page(5.4,'A small angle changes the six-feature comparison',
             'Tied ReLU uses numerical integration. The full posterior mean uses 325,632 paired draws at noise SD 0.01.')
    norms=read('local_tied.csv')
    paired=read('joint_scores.csv')
    angles=read('angle.csv')
    for j,(tag,name,desc,col) in enumerate(zip(['archived','hexagon','refined'],
            ['TMS baseline','Regular hexagon','TMS after tied ReLU search'],['0.989° gap','60° gap','Gap below 0.000001°'],[BLUE,GREEN,PURPLE])):
        if j==0:w=mat(6,'tms')
        else:
            rec,=[a for a in norms if a['tag']==['','hexagon','refined6'][j]]
            w=np.array([[float(rec[f'w{i}_{k}']) for k in range(1,7)] for i in (1,2)])
        b,=[r for r in angles if r['design']==('fit' if j==0 else tag)]
        a,=[r for r in paired if r['rule']=='all' and r['design']==tag]
        ang=np.sort(np.degrees(np.arctan2(*w[::-1])))
        gap=np.diff(np.r_[ang,ang[0]+360]).min()
        assert abs(gap-float(b['gap']))<1.e-5
        cx=.182+.318*j
        label(fig,cx,.76,name,color=col,weight='bold',fontsize=13.6)
        arrows(fig.add_axes([cx-.1,.312,.2,.407]),w,col,5.6)
        label(fig,cx,.269,desc,color=MUTED)
        label(fig,cx,.16,f"Tied ReLU    {float(b['tied_D']):.5f}",weight='bold' if j==1 else 'normal',color=col if j==1 else INK)
        label(fig,cx,.082,f"Full posterior mean    {float(a['D']):.5f}",weight='bold' if j==0 else 'normal',color=col if j==0 else INK)
    return fig


def convexity():
    fig=page(8.35,'Why one ReLU per feature cannot close the gap',
             'Five features   ·   Noise SD 0.01   ·   The shortest vector (blue dot) lies inside the shaded triangle in each design.')
    # Indices are zero-based here and one-based in the annotation.
    for j,(design,weak,i,k,expected) in enumerate([('main',4,1,2,.1542236481),
                                                    ('refined',0,1,4,.1553934994)]):
        w=mat(5,design)
        a,b=np.linalg.solve(w[:,[i,k]],w[:,weak])
        g=1-a-b
        bound=(1-.05)**4/(5*(1+a*a+b*b+g*g/19))
        assert min(a,b,g)>0 and abs(bound-expected)<1e-9
        col=C[design]
        y=.55-.444*j
        name=['Original Powell','Powell + BP'][j]
        label(fig,.038,y+.309,name,ha='left',color=col,fontsize=14.5,weight='bold')
        label(fig,.24,y+.309,f'$w_{weak+1}$ lies inside the triangle formed by zero, $w_{i+1}$ and $w_{k+1}$.',
              ha='left',fontsize=12)
        ax=fig.add_axes([.033,y-.049,.344,.31])
        corners=np.column_stack((np.zeros(2),w[:,[i,k]]))
        ax.fill(*corners,color=col+'24',edgecolor=col,lw=1.3,ls='--')
        arrows(ax,w,col,8.7)
        ax.set(xlim=(-7.4,7.4) if j else (-4.8,9.4),ylim=(-5.6,7.5) if j else (-6.9,4.7))
        offsets=[(-13,5),(5,3),(4,-6),(-12,6),(7,-8)] if not j else [
                 (-14,-11),(-12,4),(6,-3),(7,-5),(7,-7)]
        for n,(dx,dy) in enumerate(offsets):
            ax.annotate(str(n+1),w[:,n],xytext=(dx,dy),textcoords='offset points',color=INK,weight='bold')
        ax.plot(*w[:,weak],marker='o',color=BLUE,mec='white',ms=9,zorder=6)
        ax.annotate('0',(0,0),xytext=(3,9),textcoords='offset points',color=MUTED)
        ax=fig.add_axes([.56,y,.384,.244])
        names=['Tied ReLU','Untied ReLU','Bayesian decoder']
        ax.set(xlim=(0,.55),ylim=(-.5,2.75))
        ax.set_yticks([2,1,0],names,fontsize=12.5,color=INK)
        ax.set_xticks(np.arange(6)*.1)
        ax.tick_params(axis='y',pad=9)
        ax.grid(axis='x',color=FAINT)
        ax.set_axisbelow(True)
        if j:ax.set_xlabel('Normalized error D',labelpad=7)
        for pos,kind in zip([2,1,0],['tied','untied','pairs']):
            d=score(5,design,kind)
            ax.barh(pos,d,height=.4,color=col if pos else BLUE)
            ax.text(d+.009,pos,f'{d:.4f}',fontsize=11,va='center',weight='bold')
        ax.plot([bound,bound],[.58,2.38],color=INK,ls='--',lw=1.9)
        ax.text(bound,2.5,f'ReLU lower bound  {bound:.5f}',ha='center',weight='bold',fontsize=11.6)
    return fig


def setup_diagram(binary=False):
    """Typeset mathematical labels and accents together, independent of viewer fonts."""
    fig=plt.figure(figsize=(12,3.2 if binary else 6.9),facecolor='white')
    surface=fig.add_axes([0,0,1,1])
    height=fig.get_figheight()
    surface.set(xlim=(0,12),ylim=(0,height))
    surface.axis('off')

    def note(x,y,s,fs=12,color=INK,bold=False,align='center'):
        return surface.text(x,y,s,fontsize=fs,color=color,ha=align,va='center',
                            weight='bold' if bold else 'normal',math_fontfamily='dejavusans')

    def arrow(p,q,c=MUTED,dashed=False):
        surface.annotate('',xy=q,xytext=p,arrowprops=dict(
            arrowstyle='-|>',mutation_scale=14,linewidth=1.45,shrinkA=0,shrinkB=0,
            color=c,ls='--' if dashed else '-'))

    def lane(y,heading,subtitle,color,fill,boxes,feedback=()):
        note(.28,y+1.19,heading,17.2,color,True,'left')
        note(11.72,y+1.19,subtitle,12,MUTED,False,'right')
        lefts=(.28,2.26,5.18,9.02)
        rights=(1.86,4.78,8.62,11.72)
        mid=[(x+x1)/2 for x,x1 in zip(lefts,rights)]
        for i,((title,formula,detail),x,x1) in enumerate(zip(boxes,lefts,rights)):
            surface.add_patch(Rectangle((x,y-.75),x1-x,1.5,fc=fill,ec='none'))
            surface.plot([x,x1],[y+.75,y+.75],color=color,lw=2,solid_capstyle='butt')
            note(mid[i],y+.45,title,12.8,color,True)
            note(mid[i],y+.015,formula,16 if i!=3 else 14.3)
            note(mid[i],y-.467,detail,11.6,MUTED)
            if i:arrow((rights[i-1]+.045,y),(x-.045,y))
        if feedback:
            level=y-1.31
            surface.plot([mid[3],mid[3],mid[1]],[y-.75,level,level],
                         lw=1.35,ls='--',color=color)
            for j,cap in enumerate(feedback,1):
                arrow((mid[j],level),(mid[j],y-.77),color,True)
                note(mid[j]+.13,level+.25,cap,11.6,color,False,'left')

    if binary:
        lane(1.23,'Binary features','Four active features   ·   Unit-length feature vectors   ·   Noise SD 0.18',
             PURPLE,'#F5F1FA',[
             ('Input',r'$x$',r'16 bits'),
             ('Encoder',r'$Wx$',r'$N$ coordinates'),
             ('Observation',r'$h=Wx+z$','Gaussian noise added'),
             ('Decoder',r'$\hat{x}$','Estimated features')])
        note(6,.225,r'Exact recovery requires all four active features and no others.',12.4)
    else:
        lane(5.24,'Published TMS','Equal feature importance   ·   No noise   ·   No power constraint',
             BLUE,'#EDF5FC',[
             ('Input',r'$x$','Features'),
             ('Encoder',r'$h=Wx$','No bias'),
             ('Tied ReLU',r'$\hat{x}=\mathrm{ReLU}(W^\top h+b)$','Shared weights'),
             ('Squared error',r'$\|x-\hat{x}\|_2^2$','Per example')],
             (r'Train shared $W$',r'Train output biases $b$'))
        surface.plot([.28,11.72],[3.47,3.47],lw=1.1,color=FAINT)
        lane(1.72,'This study','Two coordinates   ·   Unit power per coordinate on average   ·   Noise SD 0.01',
             GREEN,'#ECF7F3',[
             ('Input',r'$x$',r'$p=0.05$'),
             ('Encoder + noise',r'$h=Wx+z$','No encoder bias'),
             ('Decoder',r'$\hat{x}=f(h)$','ReLU, MLP or posterior mean'),
             ('Normalized error',r'$D=\dfrac{\mathbb{E}[\|x-\hat{x}\|_2^2]}{Lp/3}$','Across examples')],
             (r'Update $W$ unless frozen', 'Train ReLU or MLP parameters'))
    return fig


PLOTS={'continuous_model':setup_diagram,'binary_model':lambda:setup_diagram(True),
       'readout_crossover':crossover,'silent_outputs':silent_outputs,
       'bias_and_geometry':bias_and_geometry,'powell_bp':refinement,
       'geometries':gallery,'pair_confidence':confidence,
       'error_by_active_count':breakdown,'noise_transfer':noise,'measured_error':error_map,
       'warm_start':warm_start,'six_features':six_features,'convexity':convexity}


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'figures')
    ap.add_argument('--dpi',type=int,default=150)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for name,fn in PLOTS.items():
        fig=fn()
        fig.savefig(args.out/(name+'.png'),dpi=args.dpi,metadata={'Software':'Neural feature multiplexing'})
        plt.close(fig)
        print(name,flush=True)
