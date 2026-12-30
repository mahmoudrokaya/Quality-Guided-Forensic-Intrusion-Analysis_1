"""Audit the validation decisions and score margins without reselecting the policies."""
from rules import *
def run(d):
    m=read(d)[2];z=np.load(C/('split'+d+'.npz'));va=z['va'];te=z['te']
    y=m.y.to_numpy('int8')[va];a=js(O/('policy_'+d+'_clean.json'));keys=a['views'];pol=a['methods']
    p,q,o=[u[:len(va)] for u in unpack(C/d/'clean_full.npz',keys)]
    h=formula(q,keys,m.clock.to_numpy()[va]);g=learned(js(O/('gate'+d+'.json')),p,q,o,keys)
    out=[]
    for k,r in [('FERF',h),('Learned',g)]:
        w=pol[k]['w'];cut=pol[k]['t'];s=fuse(p,r,w);b=fuse(p,r.mean(0),w);alt=fuse(p,np.ones_like(r),w)
        for control,t in [('Adaptive',s),('Frozen',b),('Unit',alt)]:
            out.append(dict(dataset=d,method=k,control=control,**score(y,t,cut),changed=int(((t>=cut)!=(s>=cut)).sum()),near=int((abs(t-cut)<.001).sum())))
    pd.DataFrame(out).to_csv(O/('validation'+d+'.csv'),index=False)
    rows=[]
    for part,idx in [('train',z['tr']),('validation',va),('test',te)]:
        t=m.iloc[idx].groupby(['capture','family'],observed=True,sort=True).size().reset_index(name='rows')
        t['split']=part;rows.append(t)
    pd.concat(rows,ignore_index=True).to_csv(O/('capture_counts'+d+'.csv'),index=False)
if __name__=='__main__':
    for d in ['17','18','U']:run(d);gc.collect()

