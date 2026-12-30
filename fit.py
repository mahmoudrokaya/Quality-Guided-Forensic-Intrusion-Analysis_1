"""Train all view and reference classifiers, then generate cross-fitted reliability inputs."""
from feature_sets import *
import xgboost as xgb
def new_model(X,y,seed):
    clf=xgb.XGBClassifier(n_estimators=96,max_depth=6,learning_rate=.08,min_child_weight=1,tree_method='hist',max_bin=128,
        subsample=.80,colsample_bytree=.80,random_state=seed,n_jobs=2,objective='binary:logistic',eval_metric='logloss')
    clf.fit(X,y)
    return clf.get_booster()
def booster(path):
    b=xgb.Booster();b.load_model(path);b.set_param({'nthread':2});return b
def build(d,mode,x,names,m,tr,ev,stage,seed):
    out=C/d;out.mkdir(exist_ok=True)
    cfg=config(d,x,names,tr,mode)
    key=mode+'_'+stage;fold=stage!='full'
    dest=out/(key+'.npz')
    if dest.exists():return
    store((out if fold else O)/(d+'_'+key+'.json'),cfg)
    views=cfg['views'];pred={};y=m.y.to_numpy('int8')
    log('Building',d,key,len(tr),len(ev),list(views),len(cfg['stats']))
    pairs=list(views.items())
    if not fold:pairs.append(('all',list(cfg['stats'])))
    for name,cs in pairs:
        save=out/(key+'_'+name+'.ubj')
        reuse=False
        if mode!='clean' and not fold:
            opt=js(O/(d+'_clean_full.json'))
            ref=opt['views'].get(name) if name!='all' else list(opt['stats'])
            if ref==cs and all(cfg['stats'][i]==opt['stats'][i] for i in cs):
                save=out/('clean_full_'+name+'.ubj');reuse=True
        if save.is_file():b=booster(save)
        else:
            z=features(x,names,tr,cs,cfg['stats'],measure=False)
            b=new_model(z,y[tr],seed);del z;gc.collect()
            b.save_model(save)
        u,q,o=features(x,names,ev,cs,cfg['stats'])
        pred[name]=b.inplace_predict(u).astype(float)
        if name!='all':pred[name+'_q']=q;pred[name+'_o']=o
        del b,u;gc.collect()
        log(d,key,name,len(cs),'reused' if reuse else 'ready')
    np.savez(out/('partial_'+key+'.npz'),**pred)
    (out/('partial_'+key+'.npz')).replace(dest)
def run(d,steps):
    x,names,m=read(d)
    tr,va,te,fold=split(d,x,names,m)
    for mode in steps:
        if mode=='oof':
            for i in range(3):
                build(d,'clean',x,names,m,tr[fold!=i],tr[fold==i],'fold'+str(i),420+i)
        else:
            build(d,mode,x,names,m,tr,np.r_[va,te],'full',42)
    log('Completed',d,steps)
if __name__=='__main__':
    for spec in sys.argv[1:]:
        d,steps=spec.split(':');run(d,steps.split(','));gc.collect()

