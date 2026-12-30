"""Separate quality and score information. Refit error models inside training only."""
from rules import *
def run(d):
    m=read(d)[2]
    sp=np.load(C/('split'+d+'.npz'))
    tr,va,te,fold=[sp[k] for k in ('tr','va','te','fold')]
    y=m.y.to_numpy('int8');n=len(va)
    z=js(O/('policy_'+d+'_clean.json'));keys=z['views'];pol=z['methods']
    p,q,o=unpack(C/d/'clean_full.npz',keys)
    full=learned(js(O/('gate'+d+'.json')),p,q,o,keys)
    h=formula(q,keys,m.clock.to_numpy()[np.r_[va,te]])
    parts=[(*unpack(C/d/('clean_fold'+str(i)+'.npz'),keys),y[tr][fold==i]) for i in range(3)]
    controls={};out=[];extra=[]
    for lab,ix in [('scores',[0,1,4]),('quality',[2,3])]:
        est={}
        for j,k in enumerate(keys):
            a=np.concatenate([covars(P,Q,M,j)[:,ix] for P,Q,M,Y in parts])
            target=np.concatenate([((P[:,j]>=.5)!=Y).astype('int8') for P,Q,M,Y in parts])
            center=a.mean(0);scale=a.std(0);scale[scale<1e-10]=1.
            model=LogisticRegression(solver='lbfgs',C=1.,max_iter=300,tol=1e-8).fit(np.clip((a-center)/scale,-8.,8.),target)
            b=np.zeros(5);c=b.copy();s=np.ones(5)
            b[ix]=model.coef_[0];c[ix]=center;s[ix]=scale
            est[k]=dict(mean=c.tolist(),scale=s.tolist(),coef=b.tolist(),intercept=float(model.intercept_[0]))
        controls[lab]=est
        a=learned(est,p,q,o,keys)
        free,multi=select(y[va],p[:n],a[:n],weights(len(keys)))
        for tag,tup in [('same',(pol['Learned']['w'],pol['Learned']['t'])),('same_multi',(pol['LearnedMulti']['w'],pol['LearnedMulti']['t'])),('reselect',free),('reselect_multi',multi)]:
            w,t=tup
            actual=fuse(p,a,w);control=fuse(p[n:],a[:n].mean(0),w)
            ref=fuse(p[n:],full[n:],w)
            row=score(y[te],actual[n:],t)
            out.append(dict(dataset=d,channel=lab,selection=tag,active=int((np.array(w)>0).sum()),t=t,valid=score(y[va],actual[:n],t)['BA'],**row,
                frozen=score(y[te],control,t)['BA'],delta=row['BA']-score(y[te],control,t)['BA'],changed=int(((actual[n:]>=t)!=(control>=t)).sum()),
                full_fixed=score(y[te],ref,t)['BA'],differences_to_full=int(((actual[n:]>=t)!=(ref>=t)).sum()),weights=json.dumps(list(w))))
    store(O/('channels'+d+'.json'),controls)
    pd.DataFrame(out).to_csv(O/('channels'+d+'.csv'),index=False)
    allp=np.load(C/d/'clean_full.npz')['all']
    for k in ['All','Equal','Global','FERF','Learned']:
        w=pol[k]['w'];r={'FERF':h,'Learned':full}.get(k,np.ones_like(h))
        a=allp if k=='All' else fuse(p,r,w)
        for variant,t in [('grid',pol[k]['t']),('distinct',choose(y[va],a[:n],np.unique(a[:n]))[1]),('cap',cap(y[va],a[:n]))]:
            extra.append(dict(dataset=d,method=k,operating=variant,cut=t,validation=score(y[va],a[:n],t)['BA'],**score(y[te],a[n:],t)))
    pd.DataFrame(extra).to_csv(O/('cutoffs'+d+'.csv'),index=False)
    print(d,[(x['channel'],x['selection'],round(x['BA'],5),round(x['delta'],6),x['differences_to_full']) for x in out])
if __name__=='__main__':
    for d in ['17','18','U']:run(d);gc.collect()

