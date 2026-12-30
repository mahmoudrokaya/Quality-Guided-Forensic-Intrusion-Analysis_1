"""Compare policies on the same predictions. Only validation labels enter selection."""
from feature_sets import *
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
GRID=np.arange(1,100)/100.
def score(y,s,t):
    return counts(y,s>=t)
def counts(y,a):
    tn,fp,fn,tp=np.bincount(2*y.astype('int32')+a.astype('int32'),minlength=4)
    rec=tp/(tp+fn) if tp+fn else np.nan;far=fp/(fp+tn) if tn+fp else np.nan
    return dict(TP=int(tp),TN=int(tn),FP=int(fp),FN=int(fn),BA=float(.5*(rec+1-far)),recall=float(rec),FPR=float(far),
      precision=float(tp/max(1,tp+fp)),F1=float(2*tp/max(1,2*tp+fp+fn)))
def choose(y,s,grid=GRID):
    m=len(grid);k=np.searchsorted(grid,s,side='right')
    h=np.bincount(k+(m+1)*y.astype(int),minlength=(m+1)*2).reshape(2,m+1)
    tn,fn=np.cumsum(h[:,:m],axis=1).astype(float);n,pos=h.sum(1)
    tp=pos-fn;fp=n-tn;ba=.5*(tp/pos+tn/n);f=2*tp/np.maximum(1.,2*tp+fn+fp)
    j=int(np.lexsort((-grid,-abs(grid-.5),f,ba))[-1])
    return (float(ba[j]),float(f[j]),-abs(float(grid[j])-.5),-float(grid[j])),float(grid[j])
def weights(k,seed=42,n=128):
    return np.vstack([np.full((1,k),1/k),np.eye(k),np.random.default_rng(seed).dirichlet(np.ones(k),size=n)])
def fuse(p,r,w):
    w=np.asarray(w);z=r*w
    return np.sum(p*z,axis=1)/np.sum(z,axis=-1)
def select(y,p,r,W):
    rp=p*r;best=bestpos=None;free=pos=None
    for j,w in enumerate(W):
        s=(rp@w)/(r@w)
        k,t=choose(y,s)
        if best is None or k>best:best=k;free=(w,t)
        if (j==0 or j>len(w)) and (bestpos is None or k>bestpos):bestpos=k;pos=(w,t)
    return free,pos
def cap(y,s):
    neg=s[y==0];allowed=len(neg)//100
    return float(np.nextafter(np.partition(neg,len(neg)-allowed-1)[len(neg)-allowed-1],np.inf))
def formula(q,keys,clock):
    r=.55+.45*q
    r[:,keys.index('temporal')]+=.2*(clock-1.)
    return r
def unpack(path,keys):
    with np.load(path) as z:
        return tuple(np.column_stack([z[k+tag] for k in keys]) for tag in ('','_q','_o'))
def covars(p,q,o,j):
    s=p[:,j]
    return np.stack([s,np.abs(2*s-1),q[:,j],o[:,j],np.abs(s-p.mean(axis=1))],axis=1)
def learn(d,keys,y,fold):
    out=C/d;est={}
    path=O/('gate'+d+'.json')
    if path.exists():return js(path)
    pieces=[]
    for i in range(3):
        cfg=js(out/(d+'_clean_fold'+str(i)+'.json'))
        assert set(cfg['views'])==set(keys),(cfg['views'].keys(),keys)
        p,q,o=unpack(out/('clean_fold'+str(i)+'.npz'),keys)
        assert len(p)==(fold==i).sum()
        pieces.append((p,q,o,y[fold==i]))
    for j,k in enumerate(keys):
        h=np.concatenate([covars(p,q,o,j) for p,q,o,_ in pieces])
        target=np.concatenate([((p[:,j]>=.5)!=lab).astype('int8') for p,q,o,lab in pieces])
        assert len(h)==len(y) and len(np.unique(target))==2
        center=h.mean(0);scale=h.std(0);scale[scale<1e-10]=1.
        z=np.clip((h-center)/scale,-8.,8.)
        model=LogisticRegression(solver='lbfgs',C=1.,max_iter=300,tol=1e-8).fit(z,target)
        est[k]=dict(mean=center.tolist(),scale=scale.tolist(),intercept=float(model.intercept_[0]),coef=model.coef_[0].tolist(),count=len(z),errors=int(target.sum()))
        del h,z
    store(path,est)
    return est
def learned(est,p,q,o,keys):
    out=[]
    for j,k in enumerate(keys):
        cm=est[k];h=covars(p,q,o,j)
        z=np.clip((h-np.array(cm['mean']))/np.array(cm['scale']),-8.,8.)
        out.append(np.maximum(.05,expit(-(z@np.array(cm['coef'])+cm['intercept']))))
    return np.column_stack(out)
def policy(y,p,r,allp,gate=None):
    n=len(y);pv=p[:n];rv=r[:n];W=weights(p.shape[1])
    eq=W[0];one=np.ones_like(rv)
    result={}
    def add(k,w,t):result[k]=dict(w=np.asarray(w).tolist(),t=float(t))
    add('All',[],choose(y,allp[:n])[1]);add('Equal',eq,choose(y,pv@eq)[1])
    for key,rel in [('Global',one),('FERF',rv),('Learned',None if gate is None else gate[:n])]:
        if rel is None:continue
        free,multi=select(y,pv,rel,W)
        add(key,*free);add(key+'Multi',*multi)
    for tag in ['','Multi']:
        a=result['FERF'+tag]
        for method in ['Unit','Mean']:
            add(method+tag,a['w'],a['t'])
        if gate is not None:
            add('GateFixed'+tag,a['w'],a['t'])
            a=result['Learned'+tag];add('LearnMean'+tag,a['w'],a['t'])
    return result
def qualities(r,mean,g=None,gmean=None):
    z=dict(Equal=np.ones((1,r.shape[1])),Global=np.ones((1,r.shape[1])),Unit=np.ones((1,r.shape[1])),Mean=mean[None,:],FERF=r)
    if g is not None:z.update(Learned=g,GateFixed=g,LearnMean=gmean[None,:])
    return z
def basekey(k):return k.replace('Multi','')
def run(d,mode):
    out=C/d;key=d+'_'+mode
    m=read(d)[2];s=np.load(C/('split'+d+'.npz'))
    tr,va,te,fold=[s[k] for k in ('tr','va','te','fold')];idx=np.r_[va,te];n=len(va)
    cfg=js(O/(key+'_full.json'));keys=list(cfg['views'])
    p,q,o=unpack(out/(mode+'_full.npz'),keys)
    allp=np.load(out/(mode+'_full.npz'))['all']
    clock=m.clock.to_numpy()[idx];r=formula(q,keys,clock)
    y=m.y.to_numpy('int8');g=None;gy=None
    if mode=='clean' and not d.startswith('r'):
        est=learn(d,keys,y[tr],fold);g=learned(est,p,q,o,keys);gy=g[:n].mean(0)
    methods=policy(y[va],p,r,allp,g)
    mean=r[:n].mean(0);rels=qualities(r,mean,g,gy)
    store(O/('policy_'+key+'.json'),dict(views=keys,mean=mean.tolist(),gmean=None if gy is None else gy.tolist(),methods=methods))
    rows=[];families=[];risks=[];scores={}
    for j,v in enumerate(keys):
        err=(p[n:,j]>=.5)!=y[te]
        def auc(q):return float(roc_auc_score(err,1-q)) if len(np.unique(err))>1 else np.nan
        risks.append(dict(view=v,ncol=len(cfg['views'][v]),avgq=float(q[n:,j].mean()),mean_multiplier=float(r[n:,j].mean()),sd_multiplier=float(r[n:,j].std()),mean_val=mean[j],AUC_Q=auc(q[n:,j]),AUC_learned=auc(g[n:,j]) if g is not None else np.nan,weight=methods['FERF']['w'][j]))
    for k,rec in methods.items():
        scores[k]=allp if k=='All' else fuse(p,rels[basekey(k)],rec['w'])
    pred={k:scores[k][n:]>=rec['t'] for k,rec in methods.items()}
    group=m.family.iloc[te].to_numpy()
    for k,rec in methods.items():
        t=rec['t'];st=scores[k];a=pred[k];z=st[n:];valid=st[:n]
        comp=('Learned' if k.startswith('Learn') else 'FERF')+('Multi' if k.endswith('Multi') else '')
        b=pred[comp]
        cut=cap(y[va],valid)
        cc=score(y[te],z,cut)
        row=dict(dataset=d,mode=mode,method=k,threshold=t,active=sum(i>0 for i in rec['w']),valid_BA=score(y[va],valid,t)['BA'],**counts(y[te],a),AUC=roc_auc_score(y[te],z),AP=average_precision_score(y[te],z),reference=comp,changed=int((a!=b).sum()),reference_correct=int(((a!=b)&(b==y[te])).sum()),reference_wrong=int(((a!=b)&(b!=y[te])).sum()),cap_cut=cut,cap_valid=score(y[va],valid,cut)['FPR'],cap_FPR=cc['FPR'],cap_recall=cc['recall'],cap_FP=cc['FP'],cap_FN=cc['FN'])
        assert row['cap_valid']<=.010000001
        rows.append(row)
        for label in np.unique(group):
            ix=group==label
            families.append(dict(method=k,family=label,support=int(ix.sum()),positive=int(y[te][ix].sum()),alerts=int(a[ix].sum()),changes=int((a[ix]!=b[ix]).sum())))
    pd.DataFrame(rows).to_csv(O/('intact_'+key+'.csv'),index=False)
    pd.DataFrame(families).to_csv(O/('family_'+key+'.csv'),index=False)
    pd.DataFrame(risks).to_csv(O/('risk_'+key+'.csv'),index=False)
    log(key,'intact',[(u['method'],round(u['BA'],6),u['changed']) for u in rows if u['method'] in ('FERF','Mean','Learned','LearnMean')])
if __name__=='__main__':
    for spec in sys.argv[1:]:
        d,modes=spec.split(':')
        for mode in modes.split(','):run(d,mode);gc.collect()

