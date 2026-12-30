"""Paired alert comparisons, cutoff diagnostics, stacked scores and repeated fits.
Run after fit. Extra prediction files are prepared by refit_views.py for seeds 43-46.
Test-set ROC summaries and disagreement minima are descriptive only.
"""
from rules import *
from refit_views import SEEDS,repeated_path
from sklearn.metrics import roc_curve
from itertools import product
def matrices(d,seed,stage,keys):
    p,q,o=unpack(repeated_path(d,42,stage),keys)
    if seed!=42:
        with np.load(repeated_path(d,seed,stage)) as z:
            p=np.column_stack([z[k] for k in keys]).astype('float64')
    return p,q,o
def logistic(a,t,b=None):
    mu=a.mean(0);sd=a.std(0);sd[sd<1e-10]=1.
    aa=(a-mu)/sd
    if b is None:aa=np.clip(aa,-8,8)
    lr=LogisticRegression(solver='lbfgs',C=1.,max_iter=300,tol=1e-8).fit(aa,t)
    assert lr.n_iter_[0]<300
    if b is not None:return lr.predict_proba((b-mu)/sd)[:,1]
    return dict(mean=mu.tolist(),scale=sd.tolist(),coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]))
def gate(pieces,keys,cut):
    est={}
    for j,k in enumerate(keys):
        h=np.concatenate([covars(p,q,o,j) for p,q,o,t in pieces])
        t=np.concatenate([((p[:,j]>=cut)!=t).astype('int8') for p,q,o,t in pieces])
        est[k]=logistic(h,t)
    return est
def irreducible(a,frozen):
    # Descending equal-score blocks. Only block boundaries are valid cutoffs.
    order=np.argsort(-frozen,kind='stable')
    u=frozen[order];v=a[order].astype('int64')
    end=np.r_[u[:-1]!=u[1:],True]
    cum=np.cumsum(1-2*v)[end]
    mis=int(v.sum()+min(0,cum.min()))
    assert mis>=0
    return mis
def rocstats(y,s):
    x,z,_=roc_curve(y,s,drop_intermediate=False)
    fp=.01
    at=float(np.interp(fp,x,z))
    ix=x<fp
    low=float(np.trapezoid(np.r_[z[ix],at],np.r_[x[ix],fp])/fp)
    assert 0<=low<=at+1e-12<=1.0000001
    j=int(np.searchsorted(x,fp,side='right'))-1
    return dict(auc=roc_auc_score(y,s),ap=average_precision_score(y,s),tpr01=at,avg_tpr01=low,
                fpr_left=x[j],fpr_right=x[j+1],rec_left=z[j],rec_right=z[j+1])
def best(v,s):
    return choose(v,s,grid=np.unique(s))[1]
def entry(v,y,s,t):
    n=len(v)
    return dict(cut=t,val_ba=score(v,s[:n],t)['BA'],val_fpr=score(v,s[:n],t)['FPR'],**score(y,s[n:],t))
def run(d,repeat=False):
    x,names,m=read(d)
    tr,va,te,fold=split(d,x,names,m)
    cfg=js(O/(d+'_clean_full.json'));keys=list(cfg['views'])
    z=js(O/('policy_'+d+'_clean.json'))
    assert keys==z['views']
    yy=m.y.to_numpy('int8');v=yy[va];y=yy[te];n=len(v)
    date=m.clock.to_numpy()[np.r_[va,te]]
    results=[];pairs=[];effects=[];details=[];extras=[]
    if not repeat:
        hashes=fingerprint(x,names,list(cfg['stats']))
        for name,sl in [('train',tr),('validation',va),('test',te)]:
            u=hashes[sl];tar=yy[sl]
            amb=np.intersect1d(u[tar==0],u[tar==1])
            for k,cols in cfg['views'].items():
                bad=sum(int((~np.isfinite(x[names.index(c),sl])).sum()) for c in cols)
                details.append(dict(dataset=d,split=name,view=k,n=len(sl),fields=len(cols),missing=bad,
                    entries=len(cols)*len(sl),mixed_hashes=len(amb),mixed_rows=int(np.isin(u,amb).sum())))
    del x
    for seed in (SEEDS if repeat else [42]):
        p,q,o=matrices(d,seed,'full',keys)
        pieces=[(*matrices(d,seed,'fold'+str(i),keys),yy[tr][fold==i]) for i in range(3)]
        g=learned(gate(pieces,keys,.5),p,q,o,keys)
        h=formula(q,keys,date)
        if seed==42:
            assert np.allclose(g,learned(js(O/('gate'+d+'.json')),p,q,o,keys),atol=1e-12,rtol=0)
        def record(tag,s):
            for method,t in [('distinct',best(v,s[:n])),('cap',cap(v,s[:n])),('grid',choose(v,s[:n])[1])]:
                results.append(dict(dataset=d,rule=tag,selection=method,**entry(v,y,s,t),**rocstats(y,s[n:])))
        def compare(tag,s,f,t):
            a=s[n:]>=t;b=f[n:]>=t
            av=counts(y,a);fv=counts(y,b);c=int((a!=b).sum())
            residual=irreducible(a,f[n:])
            assert residual<=c
            pairs.append(dict(dataset=d,rule=tag,cut=t,flips=c,added=int((a&~b).sum()),removed=int((b&~a).sum()),
                    residual=residual,BA_a=av['BA'],BA_f=fv['BA'],delta=av['BA']-fv['BA']))
        if not repeat:
            stack=logistic(np.vstack([i[0] for i in pieces]),np.concatenate([i[3] for i in pieces]),p)
            record('Stack',stack)
            for tag,rel in [('H',h),('L',g)]:
                par=z['methods']['FERF' if tag=='H' else 'Learned']
                w=par['w'];t=par['t'];s=fuse(p,rel,w);f=fuse(p,rel[:n].mean(0),w)
                record(tag,s);record('Frozen'+tag,f)
                compare(tag,s,f,t)
                geom=np.exp(np.log(rel[:n]).mean(0))
                compare(tag+'Geo',s,fuse(p,geom,w),t)
                compare(tag+'Fine',s,f,best(v,s[:n]))
                compare(tag+'Cap',s,f,cap(v,s[:n]))
            for c in [.1,.25,.5]:
                r=learned(gate(pieces,keys,c),p,q,o,keys) if c!=.5 else g
                primary=z['methods']['Learned']
                (w,t),_=select(v,p[:n],r[:n],weights(len(keys)))
                for mode,wt,th in [('fixed',primary['w'],primary['t']),('reselected',w,t)]:
                    ss=fuse(p,r,wt);ff=fuse(p,r[:n].mean(0),wt)
                    base=fuse(p,g,primary['w'])
                    extras.append(dict(dataset=d,component=c,policy=mode,**entry(v,y,ss,th),
                          frozen_ba=score(y,ff[n:],th)['BA'],flips=int(((ss[n:]>=th)!=(ff[n:]>=th)).sum()),
                          vs_L=int(((ss[n:]>=th)!=(base[n:]>=primary['t'])).sum()),auc=roc_auc_score(y,ss[n:])))
        else:
            for mix in SEEDS:
                W=weights(len(keys),seed=mix)
                for tag,rel in [('H',h),('L',g)]:
                    (w,t),_=select(v,p[:n],rel[:n],W)
                    a=fuse(p,rel,w);f=fuse(p,rel[:n].mean(0),w)
                    if seed==mix==42:
                        base=z['methods']['FERF' if tag=='H' else 'Learned']
                        assert t==base['t'] and np.array_equal(w,base['w'])
                    da=a[n:]>=t;df=f[n:]>=t
                    aa=counts(y,da);ff=counts(y,df)
                    ta=best(v,a[:n]);tf=best(v,f[:n])
                    ma=rocstats(y,a[n:]);mf=rocstats(y,f[n:])
                    effects.append(dict(tpr_a=ma['tpr01'],tpr_f=mf['tpr01'],avg_a=ma['avg_tpr01'],avg_f=mf['avg_tpr01'],
                        dataset=d,seed=seed,mixture=mix,rule=tag,cut=t,active=int((w>0).sum()),
                        valid=score(v,a[:n],t)['BA'],adaptive=aa['BA'],frozen=ff['BA'],delta=aa['BA']-ff['BA'],
                        flips=int((da!=df).sum()),residual=irreducible(da,f[n:]),FP_a=aa['FP'],FN_a=aa['FN'],
                        FP_f=ff['FP'],FN_f=ff['FN'],t_a=ta,t_f=tf,
                        fine_a=score(y,a[n:],ta)['BA'],fine_f=score(y,f[n:],tf)['BA']))
            pd.DataFrame(effects).to_csv(C/d/'progress_controls.csv',index=False)
        log(d,seed,'repeated' if repeat else 'audit','complete')
        del pieces,p,q,o,h,g
        gc.collect()
    for name,rows in [('ranking',results),('cutoff_moves',pairs),('crossed',effects),('quality_counts',details),('component',extras)]:
        if rows:pd.DataFrame(rows).to_csv(O/(name+d+'.csv'),index=False)
if __name__=='__main__':
    if sys.argv[1] not in ['audit','repeat']:raise ValueError('Choose audit or repeat')
    for ds in sys.argv[2:] or ['17','18','U']:
        run(ds,sys.argv[1]=='repeat');gc.collect()
