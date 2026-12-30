"""Wall-clock inference study. Requires fit and rules, and leaves their outputs unchanged."""
from fit import booster
from rules import *
from time import perf_counter_ns as timer
from threadpoolctl import threadpool_limits
import platform,sys,xgboost,hashlib
from pathlib import Path
# Reusing already prepared models only. Timing includes fresh feature assembly and prediction.
REPEATS=9
DATA=('17','18','U')
class TestCase:
    def __init__(self,d):
        self.d=d
        x,self.names,m=read(d)
        with np.load(C/('split'+d+'.npz')) as sp:
            te=sp['te'];val=len(sp['va'])
        self.n=len(te)
        self.x=np.ascontiguousarray(x[:,te],dtype=np.float32)
        self.clock=m.clock.to_numpy()[te]
        self.y=m.y.to_numpy('int8')[te]
        del x,m
        self.cfg=js(O/(d+'_clean_full.json'))
        self.cols=list(self.cfg['stats']);self.views=self.cfg['views']
        self.keys=list(self.views)
        self.par=js(O/('policy_'+d+'_clean.json'))
        self.gate=js(O/('gate'+d+'.json'))
        assert self.keys==self.par['views']
        self.models={};self.manifest=[]
        for k,cs in list(self.views.items())+[('all',self.cols)]:
            file=C/d/('clean_full_'+k+'.ubj')
            b=booster(file)
            assert b.num_boosted_rounds()==96 and b.num_features()==len(cs)
            self.models[k]=b
            self.manifest.append(dict(dataset=d,view=k,features=len(cs),rounds=b.num_boosted_rounds(),bytes=file.stat().st_size,
              sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        self.mix={};self.ref={};self.lo={};self.hi={}
        # Scores below serve as a validation oracle only. No timing uses them for inference.
        cache=C/d/'clean_full.npz'
        p,q,o=[a[val:] for a in unpack(cache,self.keys)]
        with np.load(cache) as sav:self.ref['All']=sav['all'][val:].copy()
        self.base=p
        self.mix['All']=(None,self.par['methods']['All']['t'])
        for lab,orig in [('H','FERF'),('L','Learned')]:
            par=self.par['methods'][orig]
            w=np.array(par['w']);t=par['t'];self.mix[lab]=(w,t)
            r=formula(q,self.keys,self.clock) if lab=='H' else learned(self.gate,p,q,o,self.keys)
            self.ref[lab]=fuse(p,r,w)
            lo=np.full(len(w),.775 if lab=='H' else .05);hi=np.ones(len(w))
            if lab=='H' and d!='18':
                lo[self.keys.index('temporal')]-=.10;hi[self.keys.index('temporal')]-=.10
            self.lo[lab]=lo;self.hi[lab]=hi
            assert ((r>=lo-1e-12)&(r<=hi+1e-12)).all()
        ref=pd.read_csv(O/('intact_'+d+'_clean.csv')).set_index('method')
        for lab,orig in [('H','FERF'),('L','Learned'),('All','All')]:
            ct=counts(self.y,self.ref[lab]>=self.mix[lab][1])
            for k in ['TP','TN','FP','FN']:assert ct[k]==ref.loc[orig,k],(d,lab,k)
        self.methods=['All','H','L']
        if d=='17':
            for k in ('H','L'):
                w,t=self.mix[k];assert w[self.keys.index('directional')]==1. and t==.01
            self.mix['Direct']=self.mix['H'];self.ref['Direct']=p[:,self.keys.index('directional')]
            assert all(np.array_equal(self.ref['Direct']>=.01,self.ref[k]>=.01) for k in ('H','L'))
            self.methods.append('Direct')
        # Sorted prefixes of one random permutation keep row order and nest the batches.
        sizes=[s for s in [1000,5000,10000,25000,50000,75000,100000] if s<self.n]+[self.n]
        perm=np.random.default_rng(83101).permutation(self.n)
        self.batches={n:np.sort(perm[:n]) for n in sizes}
    def dynamic(self,method,p,q,o,clk,w,t):
        r=formula(q,self.keys,clk) if method=='H' else learned(self.gate,p,q,o,self.keys)
        s=fuse(p,r,w)
        return s,s>=t
    def stage(self,method,p,q,o,clk,w,t,op):
        # Conditional on the same already computed scores and quality arrays.
        if op=='plain':return self.dynamic(method,p,q,o,clk,w,t)[1],len(p)
        if op=='frozen':
            mu=self.mu
            return fuse(p,mu,w)>=t,0
        a=(p-t)*w
        l=a*self.lo[method];h=a*self.hi[method]
        low=np.minimum(l,h).sum(axis=1);high=np.maximum(l,h).sum(axis=1)
        ans=low>1e-12
        need=(~ans)&(high>=-1e-12)
        n=int(need.sum())
        if n:ans[need]=self.dynamic(method,p[need],q[need],o[need],clk[need],w,t)[1]
        return ans,n
    def timed(self,n,method,rep,order,rng):
        ix=self.batches[n];w,t=self.mix[method];cfg=self.cfg['stats'];stats=self.cfg['stats']
        multi=method in ('H','L')
        if not multi:
            key='all' if method=='All' else 'directional'
            cs=self.cols if method=='All' else self.views[key]
            b=self.models[key]
        # Disk I/O, model loading, date parsing, trial setup and checks are outside the timer.
        first=timer()
        if not multi:
            z=features(self.x,self.names,ix,cs,stats,measure=False)
            mark=timer()
            s=b.inplace_predict(z).astype(float)
            mark2=timer()
            a=s>=t
            end=timer()
            prep=mark-first;trees=mark2-mark
        else:
            raw=[];qual=[];obs=[];clk=self.clock[ix];trees=0
            for key,cs in self.views.items():
                z,qi,oi=features(self.x,self.names,ix,cs,cfg)
                tick=timer()
                pred=self.models[key].inplace_predict(z).astype(float)
                trees+=timer()-tick
                raw.append(pred);qual.append(qi);obs.append(oi)
            p=np.column_stack(raw);q=np.column_stack(qual);o=np.column_stack(obs)
            mark2=timer()
            s,a=self.dynamic(method,p,q,o,clk,w,t)
            end=timer()
            prep=mark2-first-trees
        # Compare against the article after stopping the timer.
        if multi:assert np.array_equal(p,self.base[ix]),(self.d,n,method,'base')
        err=float(np.max(np.abs(s-self.ref[method][ix])))
        mismatch=int(np.count_nonzero(a!=(self.ref[method][ix]>=t)))
        assert err<1e-11 and mismatch==0,(self.d,n,method,err,mismatch)
        base=dict(dataset=self.d,method=method,n=n,trial=rep,position=order)
        row=dict(**base,total_ms=(end-first)/1e6,features_ms=prep/1e6,trees_ms=trees/1e6,
            finish_ms=(end-mark2)/1e6,flows_per_s=1.e9*n/(end-first),alerts=int(a.sum()),score_error=err,different=mismatch)
        diag=[]
        if multi:
            self.mu=np.array(self.par['mean' if method=='H' else 'gmean'])
            for j,op in enumerate(rng.permutation(['plain','frozen','screen'])):
                begin=timer()
                out,nleft=self.stage(method,p,q,o,clk,w,t,op)
                elapsed=timer()-begin
                flips=int(np.count_nonzero(out!=a))
                if op!='frozen':assert flips==0
                if n==self.n and op=='screen':
                    mode='FERF' if method=='H' else 'Learned'
                    rr=pd.read_csv(O/('range'+self.d+'.csv'))
                    chk=rr[(rr.method==mode)&(rr.operating=='selected')].iloc[0]
                    assert nleft==chk.range_candidates
                diag.append(dict(**base,order=j+1,op=op,decision_ms=elapsed/1e6,gate_rows=nleft,different=flips))
        return row,diag

def main():
    env=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,xgboost=xgboost.__version__,
             operating_system=platform.system(),release=platform.release(),logical_cpus=os.cpu_count(),nthread=2,
             blas_threads=1,clock='perf_counter_ns',timed_rounds=REPEATS,warmups=1,batch_seed=83101,order_seed=76142,
             decision_stage_seed=10422)
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as reg:
            env['cpu']=winreg.QueryValueEx(reg,'ProcessorNameString')[0].strip()
    else:env['cpu']=platform.processor()
    cases={}
    for d in DATA:
        cases[d]=TestCase(d);gc.collect()
        log('Verified inputs and saved decisions',d,cases[d].n,len(cases[d].views))
    tasks=[(d,n,mode) for d,case in cases.items() for n in case.batches for mode in case.methods]
    order=np.random.default_rng(76142);ops=np.random.default_rng(10422)
    store(O/'timing_platform.json',env)
    pd.DataFrame([v for c in cases.values() for v in c.manifest]).to_csv(O/'timing_models.csv',index=False)
    rows=[];stage=[]
    log('Warm-up',len(tasks),'conditions')
    with threadpool_limits(limits=1,user_api='blas'):
        for rep in range(REPEATS+1):
            start=time.monotonic()
            for i,k in enumerate(order.permutation(len(tasks)),1):
                d,n,mode=tasks[k]
                row,ls=cases[d].timed(n,mode,rep,i,ops)
                if rep:rows.append(row);stage.extend(ls)
            if rep:
                pd.DataFrame(rows).to_csv(O/'timing_trials.csv',index=False)
                pd.DataFrame(stage).to_csv(O/'timing_decisions.csv',index=False)
            log('Round',rep,'seconds',round(time.monotonic()-start,2),'measured batches',len(rows))
    assert len(rows)==REPEATS*len(tasks)
    log('Finished. Every alert matched the article.')
if __name__=='__main__':main()

