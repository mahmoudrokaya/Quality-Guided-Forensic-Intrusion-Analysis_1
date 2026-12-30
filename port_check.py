"""Matched 2018 refits to assess sensitivity to inclusion of the source port. Seeds 42 to 46 share weight candidates and partitions."""
from fit import new_model
from rules import *
def run():
    d='18';x,names,m=read(d)
    sp=np.load(C/'split18.npz');tr,va,te=[sp[k] for k in ('tr','va','te')]
    present=np.isfinite(x[names.index('src_port')])
    assert not np.any(present[np.r_[va,te]]) and int(present[tr].sum())==502371
    idx=np.r_[va,te];n=len(va);y=m.y.to_numpy('int8');out=[]
    for seed in range(42,47):
        path=C/('seed'+str(seed)+'.csv')
        if path.exists():out.extend(pd.read_csv(path).to_dict('records'));continue
        cache={};rows=[]
        for mode in ['clean','port']:
            cfg=js(O/('18_'+mode+'_full.json'));keys=list(cfg['views'])
            s=[];q=[]
            if seed==42:p,qq,_=unpack(C/d/(mode+'_full.npz'),keys)
            else:
                for key,cs in cfg['views'].items():
                    key=tuple(cs)
                    if key not in cache:
                        z=features(x,names,tr,cs,cfg['stats'],measure=False)
                        b=new_model(z,y[tr],seed);del z
                        u,quality,_=features(x,names,idx,cs,cfg['stats'])
                        cache[key]=(b.inplace_predict(u).astype(float),quality);del b,u
                    a,h=cache[key];s.append(a);q.append(h)
                p=np.column_stack(s);qq=np.column_stack(q)
            r=formula(qq,keys,m.clock.to_numpy()[idx])
            free,multi=select(y[va],p[:n],r[:n],weights(p.shape[1]))
            for tag,(w,t) in [('FERF',free),('FERFMulti',multi)]:
                sc=fuse(p,r,w);ref=fuse(p[n:],r[:n].mean(0),w)
                ct=score(y[te],sc[n:],t);bc=score(y[te],ref,t)
                if seed==42:
                    published=pd.read_csv(O/('intact_18_'+mode+'.csv')).set_index('method').loc[tag]
                    assert ct['TP']==published.TP and ct['FP']==published.FP
                rows.append(dict(seed=seed,mode=mode,method=tag,threshold=t,active=int((w>0).sum()),top=keys[int(w.argmax())],valid_BA=score(y[va],sc[:n],t)['BA'],**ct,frozen_BA=bc['BA'],changed=int(((sc[n:]>=t)!=(ref>=t)).sum()),weights=json.dumps(list(w))))
        pd.DataFrame(rows).to_csv(path,index=False);out.extend(rows);log('finished',seed)
    pd.DataFrame(out).to_csv(O/'port_seeds.csv',index=False)
if __name__=='__main__':run()

