"""Rebuild the values of Tables 3-10 from the aggregate result files (writes tables.json)."""
import pandas as pd,numpy as np,json,glob
from scipy import stats
from pathlib import Path
B=Path(__file__).resolve().parents[1];R=(B/'stratified/results').as_posix()+'/';S=(B/'reference').as_posix()+'/'
def mcc(r):
    tp,fp,tn,fn=[float(r[k]) for k in('TP','FP','TN','FN')];return (tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
def re(r):   # rebuild from confusion counts
    tp,fp,tn,fn=[float(r[k]) for k in('TP','FP','TN','FN')];rc=tp/(tp+fn);sp=tn/(tn+fp);p=tp/(tp+fp)
    return dict(acc=(tp+tn)/(tp+tn+fp+fn),BA=(rc+sp)/2,P=p,rec=rc,F1=2*p*rc/(p+rc),MCC=mcc(r),FPR=1-sp)
V={}
ALT={'H':'H','H0':'FrozenH','L':'L','L0':'FrozenL'}
b=pd.read_csv(R+'baselines18.csv');b=b[b['mode']=='default'].set_index('model');t=[]
for m in['Decision tree','Random forest','LightGBM','CatBoost','XGBoost']:
    q=re(b.loc[m]);t.append([q['acc'],q['BA'],q['P'],q['rec'],q['F1'],q['MCC'],b.loc[m,'AUC'],q['FPR']])
V['t3']=t
c={d:pd.read_csv(R+f'clean{d}.csv').set_index('method') for d in('17','18')};t=[]
for m in['all','best','equal','global','no_I','no_Q','no_T','FERF']:
    row=[]
    for d in('17','18'):q=re(c[d].loc[m]);row+=[q['BA'],q['F1'],q['MCC'],c[d].loc[m,'AUC']]
    t.append(row)
V['t4']=t
t=pd.read_csv(R+'transfer.csv');n=lambda x:f'{x:.6f}'.replace('-','−')
o={}
for s in t.source.unique():
    a=t[t.source==s];sr=a[a.evaluation==s].iloc[0];tg=a[a.evaluation!=s].iloc[0]
    u,v=re(sr),re(tg);o[str(s)[-2:]]=[u['BA'],u['F1'],v['acc'],v['BA'],v['P'],v['rec'],v['F1'],v['MCC'],tg.AUC,tg.AP]
L=['Source BA','Source F1','Target accuracy','Target BA','Target precision','Target recall','Target F1','Target MCC','Target ROC-AUC','Target avg. precision']
V['t5']=[[l,n(x),n(y)] for l,x,y in zip(L,o['17'],o['18'])]
V['t6']=[];V['t7']=[];con=[]
for d in('17','18'):
    f=pd.read_csv(R+f'scores{d}.csv');g=f.groupby('method')[['macro_F1','weighted_F1','BA','AUC','AP','kappa','MAE']].mean()
    V['t6'].append(g.loc[['all','equal','global','FERF']].values.tolist())
    p=f.pivot_table(index=['repeat','fold'],columns='method',values='BA')
    for k in('equal','global','all'):
        x=p['FERF']-p[k];se=x.std()*np.sqrt(1/50+.25);con.append([d,k,x.mean(),x.mean()/x.std(),2*stats.t.sf(abs(x.mean()/se),49)])
con=pd.DataFrame(con,columns=['d','k','m','dz','p']).sort_values('p');h=0;hs=[]
for i,p in enumerate(con.p):h=max(h,min(1,(6-i)*p));hs.append(h)
con['h']=hs;con=con.set_index(['k','d'])
for k in('equal','global','all'):
    for d in('17','18'):
        r=con.loc[(k,d)];f=lambda x,z:f'{x:+.{z}f}'.replace('-','−')
        md=f(r.m,6) if abs(r.m)>=5e-7 else '+0.0000003'
        ph=f'{r.h:.3f}' if r.h>=.001 else f"{r.h/10**np.floor(np.log10(r.h)):.1f} × 10^^−{int(-np.floor(np.log10(r.h)))}^^"
        V['t7'].append([md,f(r.dz,2).lstrip('+'),ph,'Favors FERF' if r.h<.05 and r.m>0 else 'Not significant'])
ts=pd.read_csv(S+'timing_summary.csv',dtype={'dataset':str});tf=pd.read_csv(S+'timing_fits.csv',dtype={'dataset':str});N={'17':'CICIDS2017','18':'CSE-CIC-IDS2018','U':'UNSW-NB15'};V['t8']=[]
for d in N:
    a=ts[(ts.dataset==d)&(ts.method=='H')&(ts.n==50000)].iloc[0];z=tf[(tf.dataset==d)&(tf.method=='H')].iloc[0]
    V['t8'].append([N[d],f'{a.us_per_flow/1000:.6f}',f'{a.flows_per_s:,.0f}',f'{a.finish_pct:.2f}',f'{z.r_squared:.6f}'])
ct={d:pd.read_csv(S+f'cutoffs{d}.csv') for d in N};V['t9']=[]
X={}
for m,l in[('All','A0: Original XGB'),('Equal','Unweighted'),('Global','Global weights'),('FERF','Full FERF'),('Learned','Learned reliability')]:
    row=[l]
    for d in N:
        r=ct[d][(ct[d].method==m)&(ct[d].operating=='grid')].iloc[0];q=re(r);X[m,d]=q['BA'];row+=[f"{q['BA']:.4f}",f"{100*q['rec']:.2f}",f"{100*q['FPR']:.2f}"]
    V['t9'].append(row)
for j,d in enumerate(N):
    best=max(round(X[m,d],4) for m in('All','Equal','Global','FERF','Learned'))
    for r in V['t9']:
        if float(r[1+3*j])==best:r[1+3*j]='**'+r[1+3*j]+'**'
V['t9'][0][0]='Original XGBoost'
V['t10']=[]
for d in('18','U'):
    it=pd.read_csv(S+f'intact_{d}_clean.csv');mv=pd.read_csv(S+f'cutoff_moves{d}.csv').set_index('rule');oc=pd.read_csv(S+f'optimal_cut{d}.csv').set_index('rule');rg=pd.read_csv(S+f'range{d}.csv')
    rk=pd.read_csv(S+f'ranking{d}.csv')
    for m,l,g in(('H','FERF','Mean'),('L','Learned','LearnMean')):
        k='FERF' if m=='H' else 'Learned';i=it[it.method==g].iloc[0];und=int(rg[(rg.method==k)&(rg.operating=='selected')].range_candidates.iloc[0])
        q=rk[rk.selection=='distinct'].set_index('rule').BA;own=100*(q[ALT[m]]-q[ALT[m+'0']])
        n2=lambda x:('+' if round(x,2)>0 else '−' if round(x,2)<0 else '')+f'{abs(x):.2f}'
        assert int(oc.loc[m,'changed'])==i.changed
        V['t10'].append([N[d],l,f'{und:,}',f"{int(i.changed):,}",f"{int(oc.loc[m,'minimum']):,}",f'{int(i.reference_correct):,} / {int(i.reference_wrong):,}',n2(100*mv.loc[m,'delta']),n2(own)])
(Path(__file__).parent/'tables.json').write_text(json.dumps(V,ensure_ascii=False,indent=1),encoding='utf8')
