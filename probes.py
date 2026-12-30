"""Matched manipulations on held-out data. Never select model settings from these outputs."""
from rules import *
from scipy.stats import t as student
def load_test(d):
    m=read(d)[2]
    split=np.load(C/('split'+d+'.npz'))
    ix=split['te'];n=len(split['va'])
    cfg=js(O/('policy_'+d+'_clean.json'));keys=cfg['views']
    p,q,o=unpack(C/d/'clean_full.npz',keys);p,q,o=p[n:].copy(),q[n:].copy(),o[n:].copy()
    clock=m.clock.to_numpy()[ix]
    r=formula(q,keys,clock);g=learned(js(O/('gate'+d+'.json')),p,q,o,keys)
    return m.iloc[ix].reset_index(drop=True),cfg,p,q,o,r,g
def paired(y,actual,alt):
    changes=actual!=alt
    return dict(changed=int(changes.sum()),fixed_by_actual=int((changes&(actual==y)).sum()),broken_by_actual=int((changes&(actual!=y)).sum()))
def summary(df,groups,filename,keys=('BA','recall','FPR','FP','FN','changed')):
    out=[]
    for val,g in df.groupby(groups,sort=False):
        info=dict(zip(groups,val if isinstance(val,tuple) else (val,)))
        for k in keys:
            if k not in g:continue
            s=g[k];info[k]=s.mean()
            if k in ('delta','BA','delta_vs_mean','delta_vs_unit','delta_vs_shuffled','flips'):
                info[k+'_sd']=s.std()
                if len(s)>1:
                    e=student.ppf(.975,len(s)-1)*s.sem();info[k+'_low']=s.mean()-e;info[k+'_high']=s.mean()+e
        out.append(dict(**info,trials=len(g)))
    pd.DataFrame(out).to_csv(O/filename,index=False)
def run(d):
    meta,cfg,p,q,o,r,g=load_test(d);pol=cfg['methods']
    y=meta.y.to_numpy('int8');m=len(y);k=p.shape[1]
    ref=pd.read_csv(O/('intact_'+d+'_clean.csv'),float_precision='round_trip').set_index('method')
    gr=meta.capture.to_numpy()
    groups=[np.flatnonzero(gr==a) for a in sorted(set(gr))]
    def wt(key):a=pol[key];return np.array(a['w']),a['t']
    av=np.array(cfg['mean']);gv=np.array(cfg['gmean'])
    perm=[];diag=[];sens=[];margins=[]
    for key in ['FERF','FERFMulti','Learned','LearnedMulti']:
        w,cut=wt(key);learn=key.startswith('Learned')
        rel=g if learn else r;const=gv if learn else av
        act=fuse(p,rel,w);base=fuse(p,const,w);unit=p@w
        assert np.isclose(score(y,act,cut)['BA'],ref.loc[key,'BA'])
        for i in range(100):
            rng=np.random.default_rng(721000+i);ix=np.arange(m)
            for j in groups:ix[j]=rng.permutation(j)
            alt=fuse(p,rel[ix],w)
            aa=act>=cut;bb=alt>=cut;ct=counts(y,bb)
            perm.append(dict(method=key,trial=i,delta=ref.loc[key,'BA']-ct['BA'],**ct,**paired(y,aa,bb)))
        # Direct decomposition about the validation mean. Check the alert crossing rule.
        b=w*const;b=b/b.sum();rat=rel/const
        shift=(b*(rat-1)*(p-base[:,None])).sum(1)/(rat@b)
        assert np.max(np.abs(shift-(act-base)))<1e-11
        bound=(b*np.abs(rat-1)*np.abs(p-base[:,None])).sum(1)/(rat@b)
        flip=(act>=cut)!=(base>=cut)
        possible=np.abs(base-cut)<=bound+1e-12
        assert not (flip&~possible).any()
        for capture,ix in [('pooled',np.arange(m))]+[(str(gr[t[0]]),t) for t in groups]:
            sub=y[ix];aa=act[ix]>=cut;bb=base[ix]>=cut;cc=unit[ix]>=cut
            diag.append(dict(method=key,capture=capture,n=len(ix),BA=counts(sub,aa)['BA'],mean_BA=counts(sub,bb)['BA'],unit_BA=counts(sub,cc)['BA'],
             unit_disagreements=int((cc!=aa).sum()),constant_shifts=int((cc!=bb).sum()),possible=int(possible[ix].sum()),median_abs=float(np.median(np.abs(shift[ix]))),p99_abs=float(np.quantile(abs(shift[ix]),.99)),mean_abs=float(np.mean(abs(shift[ix]))),**paired(sub,aa,bb)))
        # Hold the selected weights fixed when varying the selection criterion.
        n0=ref.loc[key,'cap_cut']
        for rule,tau in [('BA',cut),('one_percent',n0),('half',.5)]:
            cc=score(y,act,tau);frozen=score(y,base,tau)
            sens.append(dict(method=key,threshold_type=rule,cutoff=tau,**cc,base_BA=frozen['BA'],base_FP=frozen['FP'],base_FN=frozen['FN'],**paired(y,act>=tau,base>=tau)))
        for lo,hi in [(0,.0001),(.0001,.001),(.001,.01),(.01,.1),(.1,1.1)]:
            zone=(abs(base-cut)>=lo)&(abs(base-cut)<hi)
            margins.append(dict(method=key,lo=lo,hi=hi,n=int(zone.sum()),changed=int(flip[zone].sum()),possible=int(possible[zone].sum())))
    for stem,a in [('permutations',perm),('dependence',diag),('operating',sens),('margins',margins)]:
        pd.DataFrame(a).to_csv(O/(stem+d+'.csv'),index=False)
    summary(pd.DataFrame(perm),['method'],'shuffle_summary'+d+'.csv',['BA','changed','delta','fixed_by_actual','broken_by_actual'])
    log('Permutations done',d)
    # Independently replaced scores under known outage. 30 common draws at 50%, five at intermediate rates.
    out=[];pos=[];est=js(O/("gate"+d+".json"))
    for rate in [.1,.2,.3,.4,.5]:
        for t in range(1,1+(30 if rate==.5 else 5)):
            mask=np.random.default_rng(91000+t).random(p.shape)<rate
            z=np.where(mask,.5,p)
            # Disagreement must be recomputed from available scores and replacements.
            current_gate=learned(est,z,q,o,cfg['views'])
            for k1 in ('FERF','FERFMulti','Learned','LearnedMulti'):
                w,cut=wt(k1);dyn,mu=(current_gate,gv) if k1.startswith('Learned') else (r,av)
                a=fuse(z,np.where(mask,.05,dyn),w)>=cut
                b=fuse(z,np.where(mask,.05,mu),w)>=cut
                ct=counts(y,a);cb=counts(y,b)
                unit=fuse(z,np.where(mask,.05,1.),w)>=cut
                keep=(~mask)*w;lost=keep.sum(1)==0
                drop=((p*keep).sum(1)/np.maximum(keep.sum(1),1e-30))>=cut
                drop[lost]=.5>=cut
                cases={'Adaptive':a,'Frozen':b,'Unit':unit,'Blind':(z@w)>=cut,'Drop':drop,'DropBenign':drop&~lost}
                if rate==.5:
                    for penalty in (.01,.2):
                        cases['Adaptive'+str(penalty)]=fuse(z,np.where(mask,penalty,dyn),w)>=cut
                        cases['Frozen'+str(penalty)]=fuse(z,np.where(mask,penalty,mu),w)>=cut
                for tag,aa in cases.items():
                    out.append(dict(method=k1,policy=tag,rate=rate,trial=t,fallback=int(lost.sum()),**counts(y,aa),**paired(y,a,aa),delta=ct['BA']-counts(y,aa)['BA']))
    df=pd.DataFrame(out);df.to_csv(O/('outages'+d+'.csv'),index=False)
    summary(df,['method','policy','rate'],'outage_summary'+d+'.csv',['BA','recall','FPR','FP','FN','changed','fallback','delta'])
    log('Outage masks done',d)
    # Positive control. Exactly floor(K/2) views per flow receive random noise independent of labels.
    w=np.ones(k)/k;cut=pol['Equal']['t']
    for t in range(30):
        rng=np.random.default_rng(81000+t)
        mask=rng.random(p.shape).argsort(axis=1).argsort(axis=1)<(k//2)
        z=np.where(mask,rng.random(p.shape),p);seen=np.where(mask,.05,1.)
        ix=np.arange(m)
        for j in groups:ix[j]=rng.permutation(j)
        a=fuse(z,seen,w)>=cut;b=fuse(z,seen[ix],w)>=cut;c=(z@w)>=cut
        for method,aa in [('True',a),('Shuffled',b),('NoFlag',c)]:
            pos.append(dict(trial=t,method=method,**counts(y,aa),**paired(y,a,aa),delta=counts(y,a)['BA']-counts(y,aa)['BA']))
    df=pd.DataFrame(pos);df.to_csv(O/('positive'+d+'.csv'),index=False)
    summary(df,['method'],'positive_summary'+d+'.csv',['BA','recall','FPR','FP','FN','changed','delta'])
    log(d,'positive control complete')
if __name__=='__main__':
    for d in sys.argv[1:]:run(d);gc.collect()

