"""Summarize measured batch inference and separate, paired, final-stage runs."""
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent/'results'
def summary():
    a=pd.read_csv(D/'timing_trials.csv',dtype={'dataset':str},float_precision='round_trip')
    dec=pd.read_csv(D/'timing_decisions.csv',dtype={'dataset':str},float_precision='round_trip')
    assert set(a.trial)==set(range(1,10)) and len(a)==666 and len(dec)==1188
    assert not a.different.any() and a.score_error.max()<=1.e-11
    assert np.allclose(a.total_ms,a.features_ms+a.trees_ms+a.finish_ms,rtol=0,atol=1e-8)
    assert not dec.loc[dec.op=='screen','different'].any()
    rows=[]
    for (d,k,n),g in a.groupby(['dataset','method','n'],sort=True):
        assert len(g)==9 and g.alerts.nunique()==1
        t=g.total_ms;med=t.median()
        r={'dataset':d,'method':k,'n':n,'trials':len(t),'q1_ms':t.quantile(.25),'median_ms':med,'q3_ms':t.quantile(.75),
           'us_per_flow':1000*med/n,'flows_per_s':1000*n/med,'alerts':int(g.alerts.iloc[0])}
        for item in ('features','trees','finish'):
            x=g[item+'_ms']
            r[item+'_ms']=x.median()
            r[item+'_pct']=(100*x/t).median()
        rows.append(r)
    g=pd.DataFrame(rows);g.to_csv(D/'timing_summary.csv',index=False)
    fits=[]
    for (d,k),v in g.groupby(['dataset','method']):
        v=v.sort_values('n')
        n=v.n.to_numpy();t=v.median_ms.to_numpy()
        beta,intercept=np.polyfit(n,t,1)
        res=t-(beta*n+intercept)
        r2=1.-(res@res)/np.sum((t-t.mean())**2)
        fits.append(dict(dataset=d,method=k,sizes=len(t),min_n=n.min(),max_n=n.max(),slope_us_per_flow=beta*1000,
            intercept_ms=intercept,r_squared=r2,max_abs_residual_ms=abs(res).max()))
    fits=pd.DataFrame(fits);fits.to_csv(D/'timing_fits.csv',index=False)
    parts=[]
    for (d,k,n),v in dec.groupby(['dataset','method','n']):
        t=v.pivot(index='trial',columns='op',values='decision_ms')
        assert len(t)==9
        z=v[v.op=='screen']
        assert z.gate_rows.nunique()==1
        delta=t.screen-t.plain
        parts.append(dict(dataset=d,method=k,n=n,trials=len(t),uncertain=int(z.gate_rows.iloc[0]),plain_ms=t.plain.median(),
            screen_ms=t.screen.median(),frozen_ms=t.frozen.median(),paired_ms=delta.median(),paired_q1_ms=delta.quantile(.25),
            paired_q3_ms=delta.quantile(.75),screen_faster=int((delta<0).sum()),screen_alert_changes=z.different.max(),
            frozen_alert_changes=int(v[v.op=='frozen'].different.iloc[0])))
    h=pd.DataFrame(parts);h.to_csv(D/'timing_screen.csv',index=False)
    print('Median, interquartile range and stage fractions at 50k')
    print(g[g.n==50000][['dataset','method','q1_ms','median_ms','q3_ms','flows_per_s','trees_pct','finish_pct']].round(3).to_string(index=False))
    print('Range fits')
    print(fits.round(5).to_string(index=False))
    print('Final stage on full tests')
    print(h.loc[h.n.isin([121687,108707,73649]),['dataset','method','n','uncertain','plain_ms','screen_ms','paired_ms','screen_faster']].round(3).to_string(index=False))
    print('Full tests')
    print(g.loc[g.n.isin([121687,108707,73649]),['dataset','method','n','median_ms','flows_per_s','trees_pct','finish_pct']].round(3).to_string(index=False))
if __name__=='__main__':summary()

