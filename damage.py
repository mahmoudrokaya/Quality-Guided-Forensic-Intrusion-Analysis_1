"""Paired score recomputation after removal of raw numeric measurements."""
from fit import booster
from probes import *
def run(d):
    model=js(O/('policy_'+d+'_clean.json'))
    x,names,m=read(d)
    sp=np.load(C/('split'+d+'.npz'));te=sp['te'];y=m.y.to_numpy('int8')
    cfg=js(O/(d+'_clean_full.json'));vs=cfg['views'];keys=list(vs)
    b={v:booster(C/d/('clean_full_'+v+'.ubj')) for v in keys+['all']}
    gate=js(O/('gate'+d+'.json'))
    params=model['methods'];mu=np.array(model['mean']);gv=np.array(model['gmean'])
    _,sample=train_test_split(te,test_size=20000,stratify=y[te],random_state=881)
    z=unpack(C/d/'clean_full.npz',keys)[0][len(sp['va']):]
    rows=[];out=[]
    def evaluate(idx,block,rate,trial,deleted):
        p=[];q=[];o=[];decl=[]
        clock=m.clock.to_numpy()[idx]
        for v,cs in vs.items():
            u,a,e=features(x,names,idx,cs,cfg['stats'],deleted)
            p.append(b[v].inplace_predict(u).astype(float));q.append(a);o.append(e)
            if deleted is None:f=0
            elif isinstance(deleted,set):f=len(set(cs)&deleted)/len(cs)
            else:f=deleted[[names.index(c) for c in cs]].mean(0)
            decl.append(1.-.95*f)
            del u
        u=features(x,names,idx,list(cfg['stats']),cfg['stats'],deleted,False)
        ap=b['all'].inplace_predict(u).astype(float);del u
        p=np.column_stack(p);q=np.column_stack(q);o=np.column_stack(o)
        if deleted is None:assert np.allclose(p,z[np.searchsorted(te,idx)],atol=1e-12,rtol=0)
        announce=np.column_stack(decl);r=formula(q,keys,clock);g=learned(gate,p,q,o,keys);rel=qualities(r,mu,g,gv)
        for info,adj in [('native',1.),('declared',announce)]:
            flags={}
            for tag in ['All','Equal','Global','FERF','Learned','Unit','Mean','LearnMean','FERFMulti','MeanMulti','LearnedMulti','LearnMeanMulti']:
                a=params[tag]
                s=ap if tag=='All' else fuse(p,adj*rel[basekey(tag)],a['w'])
                flags[tag]=s>=a['t']
            for tag,pred in flags.items():
                k1=('Learned' if tag.startswith('Learn') else 'FERF')+('Multi' if tag.endswith('Multi') else '')
                ref=flags[k1];ct=counts(y[idx],pred)
                rows.append(dict(dataset=d,loss=block,rate=rate,trial=trial,information=info,method=tag,n=len(idx),**ct,**paired(y[idx],ref,pred),delta=counts(y[idx],ref)['BA']-ct['BA']))
                if block!='random':
                    label=m.family.to_numpy()[idx]
                    for name in np.unique(label):
                        j=label==name
                        out.append(dict(loss=block,information=info,method=tag,label=name,n=int(j.sum()),attacks=int(y[idx][j].sum()),flagged=int(pred[j].sum())))
        log(d,block,rate,trial)
    evaluate(te,'intact',0,0,None)
    for block,cs in cfg['blocks'].items():evaluate(te,block,1,0,set(cs))
    evaluate(sample,'random',0,0,None)
    for rate in [.10,.30,.50]:
        for trial in range(5):
            mask=np.random.default_rng(23000+trial).random((len(names),len(sample)))<rate
            evaluate(sample,'random',rate,trial+1,mask)
    f=pd.DataFrame(rows);f.to_csv(O/('field_loss'+d+'.csv'),index=False)
    pd.DataFrame(out).to_csv(O/('field_family'+d+'.csv'),index=False)
    summary(f,['loss','rate','information','method'],'field_summary'+d+'.csv',['BA','recall','FPR','FP','FN','changed','delta'])
if __name__=='__main__':
    for d in sys.argv[1:]:run(d);gc.collect()
