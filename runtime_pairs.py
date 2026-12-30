"""Full-batch paired timings of equivalent screened decisions and two unscreened references."""
from runtime_study import *
def end_to_end(case,method,op):
    # All three paths score all views freshly. Frozen has no need to measure input quality.
    n=case.n;ix=case.batches[n];w,t=case.mix[method]
    case.mu=np.asarray(case.par['mean' if method=='H' else 'gmean'])
    quality=op!='frozen'
    first=timer()
    raw=[];qual=[];obs=[]
    if quality:clk=case.clock[ix]
    for key,cs in case.views.items():
        payload=features(case.x,case.names,ix,cs,case.cfg['stats'],measure=quality)
        if quality:
            z,qi,oi=payload;qual.append(qi);obs.append(oi)
        else:z=payload
        raw.append(case.models[key].inplace_predict(z).astype(float))
    p=np.column_stack(raw)
    if quality:
        q=np.column_stack(qual);o=np.column_stack(obs)
    else:q=o=clk=None
    alerts,remaining=case.stage(method,p,q,o,clk,w,t,op)
    end=timer()
    assert np.array_equal(p,case.base)
    # Checks are outside the timing window.
    unadjusted=(case.ref[method]>=t)
    diff=int(np.count_nonzero(alerts!=unadjusted))
    if op=='frozen':
        expected=fuse(case.base,case.mu,w)>=t
        assert np.array_equal(alerts,expected)
    else:assert diff==0
    return dict(n=n,total_ms=(end-first)/1e6,alerts=int(alerts.sum()),different=diff,gate_rows=remaining)
def main():
    ctx={d:TestCase(d) for d in DATA}
    jobs=[(d,m) for d in DATA for m in ('H','L')]
    gc.collect()
    rng=np.random.default_rng(7526);rows=[]
    with threadpool_limits(limits=1,user_api='blas'):
        for rep in range(REPEATS+1):
            for pos,j in enumerate(rng.permutation(len(jobs)),1):
                d,m=jobs[j]
                for i,op in enumerate(rng.permutation(['plain','screen','frozen']),1):
                    vals=end_to_end(ctx[d],m,op)
                    if rep:rows.append(dict(dataset=d,method=m,trial=rep,block=pos,order=i,op=op,**vals))
            log('Full-batch implementation round',rep,len(rows),'timed measurements')
            if rep:pd.DataFrame(rows).to_csv(O/'timing_pairs.csv',index=False)
    assert len(rows)==162
if __name__=='__main__':main()

