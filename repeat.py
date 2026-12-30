"""Partition sensitivity on training records only. Never use the final validation or test outcomes."""
from fit import new_model
from rules import *
def minibatch(d):
    path=C/('internal'+d+'.npz')
    if path.exists():
        z=np.load(path);return z['x'],z['names'].tolist(),z['y'],z['time']
    x,n,m=read(d)
    a=np.load(C/('split'+d+'.npz'))['tr']
    idx=np.sort(np.random.default_rng(547).choice(a,100000,replace=False))
    x=np.stack([np.array(col[idx],dtype='float32') for col in x])
    y=m.y.to_numpy('int8')[idx];time=m.clock.to_numpy()[idx]
    np.savez(path,x=x,names=n,y=y,time=time,indices=idx)
    return x,n,y,time
def outer(d):
    path=C/('repeats'+d);path.mkdir(exist_ok=True)
    x,names,y,tm=minibatch(d)
    allh=fingerprint(x,names,[k for k in names if k!='src_port'])
    _,ix=np.unique(allh,return_inverse=True);ng=int(ix.max())+1
    for rr in range(10):
        rng=np.random.default_rng(3100+rr)
        a=rng.permutation(ng)[ix]%5
        b=rng.permutation(ng)[ix]%8
        for fold in range(5):
            dest=path/('%02d.csv'%(5*rr+fold))
            if dest.exists():continue
            seed=100000+100*rr+fold
            tr=np.flatnonzero((a!=fold)&(b!=0))
            va=np.flatnonzero((a!=fold)&(b==0))
            te=np.flatnonzero(a==fold)
            cfg=config(d,x,names,tr)
            h=fingerprint(x,names,list(cfg['stats']))
            test=te[~np.isin(h[te],h[np.r_[tr,va]])];val=va[~np.isin(h[va],h[tr])]
            ev=np.r_[val,test];n=len(val)
            views=cfg['views'];pv=[];qv=[];s=[]
            for j,(name,cs) in enumerate(list(views.items())+[('all',list(cfg['stats']))]):
                z=features(x,names,tr,cs,cfg['stats'],measure=False);model=new_model(z,y[tr],seed)
                del z
                u,q,_=features(x,names,ev,cs,cfg['stats'])
                scorev=model.inplace_predict(u).astype(float)
                del u,model
                if name=='all':allp=scorev
                else:pv.append(scorev);qv.append(q)
            p=np.column_stack(pv);r=formula(np.column_stack(qv),list(views),tm[ev])
            methods=policy(y[val],p,r,allp)
            rels=qualities(r,r[:n].mean(0))
            preds={}
            for k,v in methods.items():
                vals=allp if k=='All' else fuse(p,rels[basekey(k)],v['w'])
                preds[k]=vals[n:]>=v['t']
            for k,pred in preds.items():
                ref=preds['FERFMulti' if k.endswith('Multi') else 'FERF']
                s.append(dict(dataset=d,repeat=rr+1,fold=fold+1,seed=seed,train=len(tr),validation=n,test=len(test),method=k,
                    **counts(y[test],pred),different=int((ref!=pred).sum()),positive_weights=sum(t>0 for t in methods[k]['w']),threshold=methods[k]['t']))
            tmp=path/'partial.tmp'
            pd.DataFrame(s).to_csv(tmp,index=False);tmp.replace(dest)
            log('completed',d,5*rr+fold+1)
    a=pd.concat([pd.read_csv(f) for f in sorted(path.glob('*.csv'))],ignore_index=True)
    assert len(a)==500
    a.to_csv(O/('repeated'+d+'.csv'),index=False)
if __name__=='__main__':
    for d in sys.argv[1:]:outer(d)

