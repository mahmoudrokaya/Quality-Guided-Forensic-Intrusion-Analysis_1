"""Sensitivity to score cutoffs, repeated test vectors and alias stability. No test-selected threshold."""
from rules import *
def run(d):
    x,names,m=read(d)
    sp=np.load(C/('split'+d+'.npz'));tr,va,te=[sp[k] for k in ('tr','va','te')]
    cfg=js(O/(d+'_clean_full.json'));z=js(O/('policy_'+d+'_clean.json'));keys=z['views']
    aliases=[]
    for dup,can in cfg['aliases'].items():
        for tag,idx in [('train',tr),('validation',va),('test',te)]:
            a=x[names.index(dup),idx].astype('float32');b=x[names.index(can),idx].astype('float32')
            n=int(((a!=b)&~(np.isnan(a)&np.isnan(b))).sum())
            if tag=='train':assert n==0
            aliases.append(dict(removed=dup,representative=can,partition=tag,rows=len(idx),different=n))
    pd.DataFrame(aliases).to_csv(O/('aliases'+d+'.csv'),index=False)
    # Count multiplicity after preprocessing. Canonicalize missingness as in the split.
    h=fingerprint(x,names,list(cfg['stats']))[te]
    _,j,mult=np.unique(h,return_inverse=True,return_counts=True)
    a=1./mult[j];target=m.y.to_numpy('int8')
    v=target[va];y=target[te];n=len(v);idx=np.r_[va,te]
    p,q,o=unpack(C/d/'clean_full.npz',keys)
    r=formula(q,keys,m.clock.to_numpy()[idx]);g=learned(js(O/('gate'+d+'.json')),p,q,o,keys)
    out=[]
    for key in ['FERF','Learned','FERFMulti','LearnedMulti']:
        par=z['methods'][key];w=np.array(par['w'])
        rel=g if key.startswith('Learn') else r
        aa=fuse(p,rel,w);bb=fuse(p,rel[:n].mean(0),w)
        s=aa[:n]
        exact=choose(v,s,grid=np.unique(s))[1]
        for variant,cut in [('selected',par['t']),('all_validation_scores',exact),('one_percent',cap(v,s))]:
            act=aa[n:]>=cut;base=bb[n:]>=cut
            def ba(mask):return .5*(np.average(mask[y==1],weights=a[y==1])+np.average(~mask[y==0],weights=a[y==0]))
            # A score decomposition and a per-case enclosure, applicable without test labels.
            b=w*rel[:n].mean(0);b/=b.sum()
            u=rel[n:]/rel[:n].mean(0)
            e=bb[n:];margin=np.abs(e-cut)
            band=(np.abs(u-1)*b*np.abs(p[n:]-e[:,None])).sum(1)/(u@b)
            eligible=margin<=band+1e-12
            flipped=act!=base
            assert not np.any(flipped&~eligible)
            def envelope(j):return .5*(j[y==1].mean()+j[y==0].mean())
            diff=counts(y,act)['BA']-counts(y,base)['BA']
            assert abs(diff)<=envelope(flipped)+1e-12 and envelope(flipped)<=envelope(eligible)+1e-12
            out.append(dict(method=key,operating=variant,cut=cut,rows=len(y),distinct=len(mult),valid_BA=score(v,s,cut)['BA'],**counts(y,act),
                   base_BA=counts(y,base)['BA'],delta=diff,weighted_BA=ba(act),weighted_delta=ba(act)-ba(base),weighted_changes=np.average(flipped,weights=a),
                   changed=int(flipped.sum()),eligible=int(eligible.sum()),label_bound=envelope(eligible),flip_bound=envelope(flipped),
                   eligible_pos=int(eligible[y==1].sum()),eligible_neg=int(eligible[y==0].sum())))
    pd.DataFrame(out).to_csv(O/('stability'+d+'.csv'),index=False)
    log('checked',d,'max divergence',max(row['different'] for row in aliases))
if __name__=='__main__':
    for d in ['17','18','U']:run(d);gc.collect()
