"""Count alert disagreements on a fixed threshold grid. These test curves are descriptive only."""
from probes import *
def run():
    out=[]
    for d in ('17','18','U'):
        meta,cfg,p,q,o,r,g=load_test(d);n=len(meta)
        for tag in ['FERF','Learned','FERFMulti','LearnedMulti']:
            a=cfg['methods'][tag]
            if tag.startswith('Learn'):rel=g;mu=cfg['gmean']
            else:rel=r;mu=cfg['mean']
            w=np.array(a['w']);dyn=fuse(p,rel,w);fixed=fuse(p,np.array(mu),w)
            lower=np.sort(np.minimum(dyn,fixed));upper=np.sort(np.maximum(dyn,fixed))
            grid=np.arange(1,1000)/1000
            cnt=np.searchsorted(lower,grid,side='left')-np.searchsorted(upper,grid,side='left')
            assert int(cnt[np.argmin(abs(grid-a['t']))])==int(((dyn>=a['t'])!=(fixed>=a['t'])).sum())
            for t,j in zip(grid,cnt):out.append(dict(dataset=d,method=tag,threshold=t,per1000=1000*j/n,changed=int(j),n=n,selected=int(abs(a['t']-t)<1e-12)))
    pd.DataFrame(out).to_csv(O/'thresholds.csv',index=False)
if __name__=='__main__':run()

