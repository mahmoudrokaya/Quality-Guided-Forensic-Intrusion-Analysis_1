"""Repeat the primary fitted views, including the cross-fitted features, on fixed partitions."""
from fit import new_model
from feature_sets import *
SEEDS=range(42,47)
def repeated_path(d,seed,stage):
    return (C/d/('clean_'+stage+'.npz') if seed==42 else C/d/('repeat_'+str(seed)+'_'+stage+'.npz'))
def predict(d):
    x,names,m=read(d)
    tr,va,te,fold=split(d,x,names,m)
    y=m.y.to_numpy('int8')
    for stage in ['full','fold0','fold1','fold2']:
        full=stage=='full'
        i=0 if full else int(stage[-1])
        cfg=js((O if full else C/d)/(d+'_clean_'+stage+'.json'))
        train,ev=(tr,np.r_[va,te]) if full else (tr[fold!=i],tr[fold==i])
        keys=list(cfg['views'])
        assert len(ev)==len(np.load(repeated_path(d,42,stage))[keys[0]])
        todo=[s for s in SEEDS if s!=42 and not repeated_path(d,s,stage).exists()]
        if not todo:continue
        log(d,stage,'new refits',todo,len(train),len(ev))
        scores={s:{} for s in todo}
        for k,v in cfg['views'].items():
            a=features(x,names,train,v,cfg['stats'],measure=False)
            b=features(x,names,ev,v,cfg['stats'],measure=False)
            for s in todo:
                model=new_model(a,y[train],s if full else s*10+i)
                scores[s][k]=model.inplace_predict(b)
                del model
            log(d,stage,k)
            del a,b
            gc.collect()
        for s in todo:
            path=repeated_path(d,s,stage)
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,**scores[s]);tmp.replace(path)
        del scores
    log(d,'finished')
if __name__=='__main__':
    for d in sys.argv[1:] or ['17','18','U']:
        predict(d);gc.collect()
