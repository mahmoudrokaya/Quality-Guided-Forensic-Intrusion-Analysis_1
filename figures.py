"""Draw Figures 2-4 from the aggregate result files."""
import numpy as np, pandas as pd
from pathlib import Path
B=Path(__file__).resolve().parents[1];R=(B/'stratified/results').as_posix()+'/';S=(B/'reference').as_posix()+'/'
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#444','axes.linewidth':.7,
 'xtick.color':'#222','ytick.color':'#222','text.color':'#111','axes.labelcolor':'#111','xtick.major.width':.6,'ytick.major.width':.6})
BL,GR,RD='#1F4FB4','#2E8B2E','#E34948'
NM={'17':'CICIDS2017','18':'CSE-CIC-IDS2018','U':'UNSW-NB15'}
# Fig 2
fig,ax=plt.subplots(1,2,figsize=(5.75,1.95),sharey=True)
for a,d,l in zip(ax,('17','18'),'ab'):
    m=pd.read_csv(R+f'mask_means{d}.csv')
    for k,c,mk,ls,n,ms,z in[('drop','#555','D','--','Drop impaired views',3.6,2),('equal',RD,'^','-','Unweighted (A2)',4.8,3),('global',GR,'s','-','Global-weighted (A3)',4.6,3),('FERF',BL,'o','-','Full FERF (A7)',4.6,4)]:
        q=m[m.method==k];a.plot(q.rate*100,q.BA,color=c,marker=mk,ls=ls,lw=1.5,ms=ms,mec='white',mew=.5,label=n,zorder=z)
    q=m[m.method=='static'];a.plot(q.rate*100,q.BA,ls='none',marker='o',ms=7.6,mfc='none',mec='#111',mew=.8,label='Constant penalty',zorder=5)
    a.set_title(f'({l}) {NM[d]}',fontsize=8.5,fontweight='bold',pad=4);a.set_xlabel('Evidence degradation (%)');a.grid(axis='y',color='#ddd',lw=.5,ls='--');a.set_axisbelow(True)
    e=m[m.rate==.5].set_index('method').BA
    lab=[('FERF',e.FERF,0),('drop',e['drop'],0),('global',e['global'],0),('equal',e.equal,0)] if d=='17' else [('FERF',e.FERF,0),('equal',e.equal,0)]
    off={'17':{'FERF':-.004,'drop':.006,'global':.011,'equal':-.013},'18':{'FERF':0,'equal':0}}[d]
    for k,v,_ in lab:a.text(52.2,v+off[k],f'{v:.3f}',va='center',fontsize=7,clip_on=False)
    a.set_xlim(-2.5,58);a.set_ylim(.62,1.02);a.set_xticks(range(0,51,10))
ax[0].set_ylabel('Balanced accuracy')
h,l=ax[0].get_legend_handles_labels();o=[3,4,2,1,0]
fig.legend([h[i] for i in o],[l[i] for i in o],loc='lower center',ncol=5,fontsize=7,frameon=False,handlelength=1.9,columnspacing=1.1,handletextpad=.5,bbox_to_anchor=(.5,-.03))
fig.tight_layout(pad=.3,w_pad=1.2,rect=(0,.085,1,1));fig.savefig(Path(__file__).parent/'f2.png',dpi=600);plt.close()
# Fig 3
c=pd.read_csv(R+'contrasts.csv',dtype={'dataset':str})
def P(p):
    if p>=.9995:return '1.000'
    if p>=.001:return f'{p:.3f}'
    e=int(np.floor(np.log10(p)));return rf'{p/10**e:.1f}$\times$10$^{{{e}}}$'
fig,ax=plt.subplots(1,2,figsize=(5.75,1.5))
for a,d,l,u in zip(ax,('17','18'),'ab',(1e3,1e3)):
    for y,(k,n,col,mk) in enumerate([('global','vs. Global-weighted',GR,'s'),('equal','vs. Unweighted',RD,'^'),('all','vs. Original XGBoost',BL,'o')]):
        r=c[(c.dataset==d)&(c.control==k)].iloc[0]
        a.plot([r.low*u,r.high*u],[y,y],color=col,lw=1.6,solid_capstyle='butt');
        for e in(r.low,r.high):a.plot([e*u]*2,[y-.12,y+.12],color=col,lw=1.2)
        a.plot(r['mean']*u,y,mk,color=col,ms=6,mec='white',mew=.6,zorder=4)
        a.text(1.0,y+.27,rf'$p_{{adj}}$ = {P(r.holm)}',transform=a.get_yaxis_transform(),ha='right',fontsize=7)
    a.axvline(0,color='#444',lw=.8,ls='--',zorder=1);a.set_ylim(-.5,2.65);a.set_yticks([0,1,2])
    a.set_yticklabels(['vs. Global-\nweighted','vs. Unweighted','vs. Original\nXGBoost'] if d=='17' else ['']*3,fontsize=7.4);a.tick_params(axis='y',length=0)
    a.set_title(f'({l}) {NM[d]}',fontsize=8.5,fontweight='bold',pad=3);a.set_xlabel('BA difference, FERF − comparator (×10$^{-3}$)');a.grid(axis='x',color='#ddd',lw=.5,ls='--');a.set_axisbelow(True)
ax[0].set_xlim(-.45,1.05);ax[1].set_xlim(-1.6,8.6)
fig.tight_layout(pad=.3,w_pad=1.2);fig.savefig(Path(__file__).parent/'f3.png',dpi=600);plt.close()
# Fig 4
T=S
t=pd.read_csv(T+'timing_summary.csv',dtype={'dataset':str});f=pd.read_csv(T+'timing_fits.csv',dtype={'dataset':str})
fig,ax=plt.subplots(1,3,figsize=(5.75,1.62),sharey=True)
for a,d,l,col in zip(ax,('17','18','U'),'abc',(BL,RD,GR)):
    q=t[(t.dataset==d)&(t.method=='H')];g=f[(f.dataset==d)&(f.method=='H')].iloc[0]
    x=np.array([0,q.n.max()]);a.plot(x/1e3,(g.intercept_ms+g.slope_us_per_flow*x/1e3),'--',color=col,lw=1.1,label='Linear fit',zorder=2)
    a.errorbar(q.n/1e3,q.median_ms,yerr=[q.median_ms-q.q1_ms,q.q3_ms-q.median_ms],fmt='o',color=col,ms=4.4,mec='white',mew=.5,elinewidth=.8,capsize=1.6,label='Measured (median, IQR)',zorder=3)
    a.set_title(f'({l}) {NM[d]}',fontsize=8.2,fontweight='bold',pad=3);a.grid(axis='y',color='#ddd',lw=.5,ls='--');a.set_axisbelow(True);a.set_xlim(-3,130);a.set_ylim(0,400);a.set_xticks([0,50,100])
    a.text(.97,.06,f'{g.slope_us_per_flow:.2f} µs per record\n$R^2$ = {g.r_squared:.6f}',transform=a.transAxes,ha='right',va='bottom',fontsize=6.9)
    a.legend(loc='upper left',fontsize=6.5,frameon=False,handlelength=1.5,borderpad=.1,labelspacing=.25)
ax[0].set_ylabel('Inference time (ms)');ax[1].set_xlabel('Number of network-flow records (thousands)')
fig.tight_layout(pad=.3,w_pad=.7);fig.savefig(Path(__file__).parent/'f4.png',dpi=600);plt.close()
