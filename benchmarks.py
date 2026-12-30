"""Additional single-model baselines. Refit on the same eligible inputs and identical row sets."""
from rules import *
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
def run(d):
    x,names,m=read(d)
    sp=np.load(C/('split'+d+'.npz'));tr,va,te=[sp[k] for k in ('tr','va','te')]
    cfg=js(O/(d+'_clean_full.json'));cols=list(cfg['stats'])
    y=m.y.to_numpy('int8')
    train=features(x,names,tr,cols,cfg['stats'],measure=False)
    pred=features(x,names,np.r_[va,te],cols,cfg['stats'],measure=False)
    n=len(va);scores=[];out=[]
    for tag,clf in [
        ('CatBoost',CatBoostClassifier(iterations=300,learning_rate=.05,depth=8,loss_function='Logloss',eval_metric='AUC',random_seed=42,verbose=False,allow_writing_files=False,thread_count=2)),
        ('LightGBM',LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=63,colsample_bytree=.8,class_weight='balanced',n_jobs=2,random_state=42,verbosity=-1)),
        ('DecisionTree',DecisionTreeClassifier(criterion='gini',class_weight='balanced',random_state=42)),
        ('RandomForest',RandomForestClassifier(n_estimators=200,class_weight='balanced_subsample',n_jobs=2,random_state=42))]:
        cache=C/d/('baseline_'+tag+'.npy')
        log('Start',d,tag)
        if not cache.exists():
            clf.fit(train,y[tr])
            s=clf.predict_proba(pred)[:,1].astype(float)
            np.save(cache,s)
        else:s=np.load(cache)
        assert len(s)==n+len(te) and np.isfinite(s).all()
        for method,t in [('grid',choose(y[va],s[:n])[1]),('distinct',choose(y[va],s[:n],np.unique(s[:n]))[1]),('cap',cap(y[va],s[:n]))]:
            scores.append(dict(dataset=d,model=tag,operating=method,cut=t,val_BA=score(y[va],s[:n],t)['BA'],**score(y[te],s[n:],t),auc=roc_auc_score(y[te],s[n:]),AP=average_precision_score(y[te],s[n:])))
            for name,g in m.iloc[te].reset_index(drop=True).groupby('family',observed=True):
                ix=g.index.to_numpy()
                out.append(dict(dataset=d,model=tag,operating=method,family=name,n=len(g),alerts=int((s[n:][ix]>=t).sum())))
        log(d,tag,scores[-3]['BA'],scores[-3]['recall'])
        del clf;gc.collect()
        pd.DataFrame(scores).to_csv(O/('baselines'+d+'.csv'),index=False)
        pd.DataFrame(out).to_csv(O/('baseline_families'+d+'.csv'),index=False)
if __name__=='__main__':
    for d in (sys.argv[1:] or ['17','18','U']):run(d);gc.collect()

