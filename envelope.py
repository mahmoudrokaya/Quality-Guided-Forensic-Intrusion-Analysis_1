"""Score-only sign test for every multiplier vector in a prescribed box, plus direct checks."""
from probes import *
def run(d):
    m,cfg,p,q,o,h,g=load_test(d)
    n=len(m);key=cfg['views'];y=m.y.to_numpy('int8');out=[]
    # The time context is fixed by data collection in these held-out files.
    assert (m.clock.to_numpy()==(1. if d=='18' else .5)).all()
    for k in ('FERF','Learned','FERFMulti','LearnedMulti'):
        v=cfg['methods'][k];w=np.array(v['w'])
        if k.startswith('FERF'):
            lo=np.full(len(w),.775);hi=np.ones_like(w)
            if d!='18':
                lo[key.index('temporal')]-=.1;hi[key.index('temporal')]-=.1
            mu=np.asarray(cfg['mean']);r=h
        else:
            lo=np.full(len(w),.05);hi=np.ones_like(w)
            mu=np.asarray(cfg['gmean']);r=g
        assert np.all(r>=lo-1e-12) and np.all(r<=hi+1e-12) and np.all(mu>=lo-1e-12) and np.all(mu<=hi+1e-12)
        # No measured reliabilities are used to form the rectangle or to test its sign.
        for row in pd.read_csv(O/('stability'+d+'.csv'),float_precision='round_trip').to_dict('records'):
            if row['method']!=k:continue
            t=row['cut']
            a=(p-t)*w
            lower=(np.where(a<0,hi,lo)*a).sum(1);upper=(np.where(a<0,lo,hi)*a).sum(1)
            assert np.all(lower<=upper+1e-13)
            # Deliberately leave near-boundary cases undecided.
            always_yes=lower>1e-12;always_no=upper< -1e-12
            eligible=~(always_yes|always_no)
            act=fuse(p,r,w);base=fuse(p,mu,w)
            b=w*mu;b=b/b.sum();u=r/mu
            bound=(b*np.abs(u-1)*np.abs(p-base[:,None])).sum(1)/(u@b)
            direct=np.abs(base-t)<=bound+1e-12
            changes=(act>=t)!=(base>=t)
            assert np.all((act>=t)[always_yes]) and np.all((base>=t)[always_yes])
            assert not np.any((act>=t)[always_no]) and not np.any((base>=t)[always_no])
            assert not np.any(changes&~(eligible&direct))
            assert changes.sum()==row['changed'] and direct.sum()==row['eligible']
            assert np.all(np.abs(act-base)<=bound+1e-12)
            out.append(dict(dataset=d,method=k,operating=row['operating'],threshold=t,n=n,always_alert=int(always_yes.sum()),never_alert=int(always_no.sum()),range_candidates=int(eligible.sum()),range_fraction=eligible.mean(),direct_candidates=int(direct.sum()),intersection=int((eligible&direct).sum()),actual=int(changes.sum()),mean_displacement=np.abs(act-base).mean(),positive_changes=int((changes&(y==1)).sum()),negative_changes=int((changes&(y==0)).sum())))
    df=pd.DataFrame(out);df.to_csv(O/('range'+d+'.csv'),index=False)
    print(d,df.loc[df.operating=='selected',['method','range_candidates','direct_candidates','intersection','actual']].to_string(index=False))
if __name__=='__main__':
    for d in ['17','18','U']:run(d);gc.collect()

