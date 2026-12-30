"""Regenerate all article figures from the aggregate results."""
from pathlib import Path
import os
D=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(D/'local/mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import pandas as pd,numpy as np
O=D/'results';ink='#192f4a';blue='#00696e';brown='#b94b18';gray='#687080';line='#d6dce3'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.8,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#707b89','axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.titleweight':'bold','axes.titlecolor':ink,'axes.labelsize':8.5,'axes.titlesize':9.4,'axes.axisbelow':True,'lines.linewidth':1.35})
ds=['17','18','U'];titles=['CICIDS2017','CSE-CIC-IDS2018','UNSW-NB15']
def end(f,name):
    f.savefig(O/(name+'.png'),dpi=500,bbox_inches='tight',pad_inches=.055,facecolor='white')
    plt.close(f)
def curves():
    # Display raw and minimum disagreement on separate linear scales for H and L.
    fig,axes=plt.subplots(2,2,figsize=(7,3.54),sharex=True,sharey='row')
    fig.subplots_adjust(left=.123,right=.978,bottom=.245,top=.886,hspace=.155,wspace=.12)
    for j,d in enumerate(['18','U']):
        data=pd.read_csv(O/('sweep'+d+'.csv'),float_precision='round_trip')
        for i,k in enumerate(['H','L']):
            a=axes[i,j];q=data[data.rule==k].sort_values('threshold')
            assert len(q)==999 and np.all(q.minimum<=q.changed)
            t=q.threshold.to_numpy();sel=q.selected.to_numpy()==1
            raw=q.changed.to_numpy()*1000/q.n.to_numpy()
            low=q.minimum.to_numpy()*1000/q.n.to_numpy()
            a.fill_between(t,0,raw,color='#B8D4E5',alpha=.73,lw=0)
            a.plot(t,raw,color=ink,lw=1.0,zorder=3)
            a.plot(t,low,color=brown,lw=1.05,zorder=4)
            a.axvline(t[sel][0],color=gray,lw=.8,ls=(0,(2,2)),zorder=2)
            for values,color,mark in [(raw,ink,'o'),(low,brown,'s')]:
                a.scatter(t[sel],values[sel],marker=mark,facecolor=color,edgecolors='white',linewidths=.5,s=24,zorder=5,clip_on=False)
            a.set_yticks([0,20,40] if i==0 else [0,100,200])
            a.set_ylim(-1.5 if i==0 else -10,43 if i==0 else 250)
            a.set_xlim(0,1);a.set_xticks(np.arange(0,1.01,.2))
            a.tick_params(labelsize=8.6,length=2,pad=2)
            a.grid(axis='y',color=line,lw=.45)
            if i==0:a.set_title(['(a)  CSE-CIC-IDS2018','(b)  UNSW-NB15'][j],pad=6)
            if j==0:a.set_ylabel(k,rotation=0,labelpad=10,verticalalignment='center',fontweight='bold',fontsize=10)
    fig.text(.011,.562,'Changes per 1,000 flows',va='center',rotation='vertical',fontsize=9.2)
    fig.text(.54,.118,'Adaptive decision threshold',ha='center',fontsize=9.3)
    fig.legend(handles=[Line2D([0],[0],marker='o',ms=4.6,color=ink,label='Same frozen cutoff'),
                        Line2D([0],[0],marker='s',ms=4.5,color=brown,label='Best matching frozen cutoff')],
               loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.54,-.022),fontsize=9.3)
    end(fig,'threshold')

def ports():
    z=pd.read_csv(O/'port_seeds.csv');z=z[z.method=='FERF']
    f,ax=plt.subplots(1,2,figsize=(6.55,2.77),sharey=True)
    f.subplots_adjust(left=.105,bottom=.22,right=.98,top=.87,wspace=.12)
    for i,a in enumerate(ax):
        for mode,color,marker in [('clean',blue,'o'),('port',brown,'s')]:
            q=z[z['mode']==mode]
            a.plot(q.seed,q[['valid_BA','BA'][i]],marker=marker,color=color,markersize=4.3,linestyle='none')
        a.set_title(['(a)   Validation','(b)   Later test days'][i])
        a.set_ylim(.415,.92);a.set_yticks([.45,.55,.65,.75,.85]);a.grid(axis='y',color=line)
        a.set_xticks([42,43,44,45,46]);a.set_xlim(41.65,46.35)
    ax[0].set_ylabel('Balanced accuracy')
    f.legend(handles=[Line2D([0],[0],marker='o',color=blue,ls='none',label='Port excluded'),Line2D([0],[0],marker='s',ls='none',color=brown,label='Port retained')],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.54,-.04))
    end(f,'ports')
def outage():
    f,ax=plt.subplots(1,2,figsize=(6.55,2.97),sharey=False)
    f.subplots_adjust(left=.105,bottom=.31,right=.97,top=.89,wspace=.27)
    for i,(a,d) in enumerate(zip(ax,['18','U'])):
        t=pd.read_csv(O/('outage_summary'+d+'.csv'));t=t[t.method=='FERF']
        z=pd.read_csv(O/('intact_'+d+'_clean.csv')).set_index('method')
        for key,k,col,ls,mk in [('Blind','Unit',gray,'--','^'),('Drop','Unit','#3a518b','-.','D'),('Frozen','Mean',brown,'-','s'),('Adaptive','FERF',blue,':','o')]:
            q=t[t.policy==key].sort_values('rate')
            a.plot([0,*q.rate],[z.loc[k,'BA'],*q.BA],label=key,color=col,ls=ls,marker=mk,markersize=4.3 if key=='Frozen' else 3.4,mfc='white' if key!='Adaptive' else col,lw=1.3)
        a.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0));a.set_xticks(np.arange(0,.51,.1));a.tick_params(axis='x',labelsize=7.5)
        a.grid(axis='y',color=line,lw=.5);a.set_xlim(-.017,.515)
        a.set_title(['(a)   CSE-CIC-IDS2018','(b)   UNSW-NB15'][i])
    ax[0].set_ylabel('Balanced accuracy')
    f.text(.53,.155,'Probability of losing a view score',ha='center',fontsize=8.7)
    f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.53,-.015),columnspacing=1.3)
    end(f,'outages')

def compute():
    pts=pd.read_csv(O/'timing_summary.csv',dtype={'dataset':str})
    fits=pd.read_csv(O/'timing_fits.csv',dtype={'dataset':str})
    fig,axs=plt.subplots(1,3,figsize=(6.9,3.07),sharey=True)
    fig.subplots_adjust(left=.10,right=.985,top=.877,bottom=.298,wspace=.145)
    codes=[('All','All features','#596b85','^',(0,(1.2,1.5))),('H','Heuristic (H)',blue,'o','-'),('L','Learned (L)',brown,'s',(0,(4.5,2.1)))]
    for i,(ax,d) in enumerate(zip(axs,ds)):
        for k,tag,col,mk,ls in codes:
            q=pts[(pts.dataset==d)&(pts.method==k)].sort_values('n')
            fit=fits[(fits.dataset==d)&(fits.method==k)].iloc[0]
            x=q.n.to_numpy()/1000
            pred=fit.intercept_ms+fit.slope_us_per_flow*x
            med=q.median_ms.to_numpy()
            assert np.isclose(1-(np.square(med-pred)).sum()/np.square(med-med.mean()).sum(),fit.r_squared)
            ax.plot(x,pred,ls=ls,color=col,lw=1.4,zorder=2)
            ax.errorbar(x,med,yerr=[med-q.q1_ms.to_numpy(),q.q3_ms.to_numpy()-med],linestyle='none',fmt=mk,
                       mfc=col,mec='white',mew=.44,color=col,ms=4.1,capsize=2,elinewidth=.86,capthick=.95,zorder=3)
        ax.set_ylim(-11,458)
        ax.set_yticks([0,100,200,300,400])
        ax.set_xlim(-2.1,[126,113,77][i])
        ax.set_xticks([np.arange(0,126,25),np.arange(0,101,25),np.arange(0,76,25)][i])
        ax.tick_params(axis='x',labelsize=8.15,pad=3,length=3)
        ax.tick_params(axis='y',labelsize=8.3,pad=4,length=3)
        ax.set_title('('+chr(97+i)+')  '+titles[i],pad=7,fontsize=9.5)
        ax.grid(axis='y',color=line,lw=.56)
    axs[0].set_ylabel('Batch inference time (ms)',labelpad=5,fontsize=9.3)
    fig.text(.538,.154,'Flows per batch (thousands)',ha='center',fontsize=9.3)
    fig.legend(handles=[Line2D([0],[0],color=col,ls=ls,marker=mk,mec='white',mew=.4,label=tag,ms=5.2) for k,tag,col,mk,ls in codes],
        loc='lower center',bbox_to_anchor=(.54,-.009),ncol=3,columnspacing=1.9,frameon=False,fontsize=9.0,handletextpad=.56)
    end(fig,'scalability')
if __name__=='__main__':curves();ports();outage();compute()

