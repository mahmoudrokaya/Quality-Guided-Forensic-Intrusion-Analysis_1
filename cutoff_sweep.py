"""Minimum number of decisions that no common threshold on frozen scores can reproduce.
Uses predicted decisions only, including all-or-none tied groups. No cutoff is deployed.
"""
from operating_controls import *
from itertools import product
def exhaustive_test():
    # Compare integer sweep against all attainable classifications on tiny tied examples.
    for a0 in product([0,1], repeat=4):
        a=np.array(a0,dtype=bool)
        for g0 in product([0.,.5,1.], repeat=4):
            g=np.array(g0)
            exact=min(np.sum(a!=(g>=t)) for t in [0,.5,1,np.inf])
            assert irreducible(a,g)==exact
def sweep(s,f,thresholds):
    # Equivalent independent grouped computation in increasing frozen-score order.
    ix=np.argsort(f,kind='stable');sf=s[ix]
    start=np.r_[0,np.nonzero(np.diff(f[ix]))[0]+1]
    size=np.diff(np.r_[start,len(f)])
    for t in thresholds:
        pos=(sf>=t).astype('int64')
        P=np.add.reduceat(pos,start)
        # All alerts initially. Each removed block changes mismatch by 2P - block size.
        mismatch=np.r_[0,np.cumsum(2*P-size)]+len(f)-P.sum()
        k=int(mismatch.argmin())
        raw=int(((s>=t)!=(f>=t)).sum())
        assert 0<=mismatch[k]<=raw
        yield dict(threshold=t,n=len(s),changed=raw,minimum=int(mismatch[k]),groups=len(size),
                    tie_size=int(size.max()),adaptive_alerts=int(P.sum()),best_frozen_count=int(size[k:].sum()))
def run(d):
    z=js(O/('policy_'+d+'_clean.json'));keys=z['views']
    x,names,m=read(d);tr,va,te,fold=split(d,x,names,m);n=len(va)
    p,q,o=unpack(C/d/'clean_full.npz',keys)
    h=formula(q,keys,m.clock.to_numpy()[np.r_[va,te]])
    g=learned(js(O/('gate'+d+'.json')),p,q,o,keys)
    vals=pd.read_csv(O/'thresholds.csv',dtype={'dataset':str},float_precision='round_trip')
    out=[];sel=[]
    for meth,tag,r in [('FERF','H',h),('Learned','L',g),('FERFMulti','H+',h),('LearnedMulti','L+',g)]:
        k=z['methods'][meth];w=k['w'];t=k['t']
        s=fuse(p[n:],r[n:],w);f=fuse(p[n:],r[:n].mean(0),w)
        u=next(sweep(s,f,[t]))
        assert irreducible(s>=t,f)==u['minimum']
        sel.append(dict(dataset=d,rule=tag,**u,rounded6=irreducible(s>=t,np.round(f,6)),
                       rounded10=irreducible(s>=t,np.round(f,10))))
        if not tag.endswith('+') and d!='17':
            ref=vals[(vals.dataset==d)&(vals.method==meth)]
            for a,row in zip(sweep(s,f,ref.threshold),ref.itertuples()):
                assert a['changed']==row.changed
                out.append(dict(dataset=d,rule=tag,selected=row.selected,**a))
    pd.DataFrame(sel).to_csv(O/('optimal_cut'+d+'.csv'),index=False)
    if out:pd.DataFrame(out).to_csv(O/('sweep'+d+'.csv'),index=False)
    log(d,'disagreement sweep',[(v['rule'],v['changed'],v['minimum']) for v in sel])
if __name__=='__main__':
    exhaustive_test()
    for d in ['17','U','18']:run(d)
