"""Controlled loss on both validation and test. No fitting on either partition."""
from operating_controls import *
from fit import booster
def dis(a,g):
    v,c,n=np.unique(g,return_inverse=True,return_counts=True)
    k=np.bincount(c,weights=a,minlength=len(v)).astype('int64')
    forced=int(np.minimum(k,n-k).sum())
    count=int(a.sum());mi=irreducible(a,g)
    assert forced<=mi<=min(count,len(a)-count)
    return dict(alerts=count,minimum=mi,ratio=mi/count if count else np.nan,split_tie=forced)
def run(d):
    x,names,m=read(d)
    tr,va,te,fold=split(d,x,names,m)
    idx=np.r_[va,te];n=len(va)
    y=m.y.to_numpy('int8');v=y[va];y=y[te]
    cfg=js(O/(d+'_clean_full.json'));keys=list(cfg['views'])
    z=js(O/('policy_'+d+'_clean.json'));clk=m.clock.to_numpy()[idx]
    gate_model=js(O/('gate'+d+'.json'))
    ensemble={k:booster(C/d/('clean_full_'+k+'.ubj')) for k in keys}
    pivots=[];outputs=[]
    for block in ['intact','timing','reverse','counters']:
        if block=='intact':p,q,o=unpack(C/d/'clean_full.npz',keys)
        else:
            values=[];missing=set(cfg['blocks'][block])
            for k,cs in cfg['views'].items():
                u,qi,oi=features(x,names,idx,cs,cfg['stats'],missing)
                values.append((ensemble[k].inplace_predict(u).astype(float),qi,oi))
                del u
            p,q,o=(np.column_stack(vs) for vs in zip(*values))
        for tag,rel,method,mu in [('H',formula(q,keys,clk),'FERF','mean'),('L',learned(gate_model,p,q,o,keys),'Learned','gmean')]:
            pars=z['methods'][method];w=pars['w'];t=pars['t']
            adaptive=fuse(p,rel,w);a=adaptive[n:]>=t
            at=best(v,adaptive[:n])
            controls={'intact':np.array(z[mu]),'matched':rel[:n].mean(0)}
            if block=='intact':
                assert np.allclose(controls['matched'],controls['intact'],rtol=0,atol=1e-12)
                controls={'arithmetic':controls['intact'],'geometric':np.exp(np.log(rel[:n]).mean(0))}
            for name,b in controls.items():
                f=fuse(p,b,w);ft=best(v,f[:n])
                ba=counts(y,a)['BA'];bf=score(y,f[n:],t)['BA']
                e=score(y,adaptive[n:],at)['BA'];g=score(y,f[n:],ft)['BA']
                rec=dict(dataset=d,loss=block,rule=tag,reference=name,cut=t,shared_a=ba,shared_f=bf,
                         diff=ba-bf,flips=int((a!=(f[n:]>=t)).sum()),**dis(a,f[n:]),
                         t_a=at,t_f=ft,own_a=e,own_f=g,own_delta=e-g)
                outputs.append(rec)
                if block=='intact' and name=='arithmetic':
                    for typ,cut in [('primary',t),('cap',cap(v,adaptive[:n])),('fine',at)]:
                        flag=adaptive[n:]>=cut
                        pivots.append(dict(dataset=d,rule=tag,setting=typ,cut=cut,flips=int((flag!=(f[n:]>=cut)).sum()),
                                           **dis(flag,f[n:])))
        log(d,block,'evaluated')
    pd.DataFrame(outputs).to_csv(O/('block_controls'+d+'.csv'),index=False)
    pd.DataFrame(pivots).to_csv(O/('disagreement'+d+'.csv'),index=False)
if __name__=='__main__':
    for d in sys.argv[1:] or ['17','U','18']:run(d);gc.collect()
