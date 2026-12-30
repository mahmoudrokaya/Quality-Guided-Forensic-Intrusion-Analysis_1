"""Validation sensitivity to outage weight. Shared random masks across settings."""
from probes import *
def run(d):
    m=read(d)[2];va=np.load(C/('split'+d+'.npz'))['va']
    cfg=js(O/('policy_'+d+'_clean.json'));keys=cfg['views'];pol=cfg['methods']
    p,q,o=[a[:len(va)] for a in unpack(C/d/'clean_full.npz',keys)]
    h=formula(q,keys,m.clock.to_numpy()[va]);y=m.y.to_numpy('int8')[va]
    est=js(O/('gate'+d+'.json'));out=[]
    for trial in range(1,31):
        mask=np.random.default_rng(673100+trial).random(p.shape)<.5
        z=np.where(mask,.5,p)
        g=learned(est,z,q,o,keys)
        for k,r in [('FERF',h),('Learned',g)]:
            w=pol[k]['w'];cut=pol[k]['t']
            for penalty in (.01,.05,.2):
                a=fuse(z,np.where(mask,penalty,r),w)>=cut
                out.append(dict(dataset=d,method=k,trial=trial,penalty=penalty,**counts(y,a)))
    df=pd.DataFrame(out)
    df.to_csv(O/('penalty_trials'+d+'.csv'),index=False)
    summary(df,['method','penalty'],'penalties'+d+'.csv')
    print(d,df.groupby(['method','penalty']).BA.mean())
if __name__=='__main__':
    for d in ['17','18','U']:run(d);gc.collect()

