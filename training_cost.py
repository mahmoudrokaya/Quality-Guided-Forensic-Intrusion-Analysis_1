"""One fresh process per dataset. Measure the primary model fits and process memory.
Requires the clean split, policy and reference predictions from the fit step.
"""
import subprocess,sys,os,json,tempfile,platform
from pathlib import Path
from time import perf_counter
def peak_mib():
    if sys.platform=='win32':
        import ctypes
        from ctypes import wintypes as W
        class Counters(ctypes.Structure):
            _fields_=[('cb',W.DWORD),('faults',W.DWORD)]+[(k,ctypes.c_size_t) for k in
                ['peak','current','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile']]
        c=Counters();c.cb=ctypes.sizeof(c)
        proc=ctypes.windll.kernel32.GetCurrentProcess
        proc.restype=W.HANDLE
        info=ctypes.windll.psapi.GetProcessMemoryInfo
        info.argtypes=[W.HANDLE,ctypes.POINTER(Counters),W.DWORD]
        if not info(proc(),ctypes.byref(c),c.cb):raise ctypes.WinError()
        return c.peak/1048576.
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576. if sys.platform=='darwin' else 1024.)

def run(d,tmp):
    import fit,rules,numpy as np,gc
    from threadpoolctl import threadpool_limits
    x,names,m=fit.read(d)
    with np.load(fit.C/('split'+d+'.npz')) as split:
        tr,va,te,fold=[split[k] for k in ('tr','va','te','fold')]
    y=m.y.to_numpy('int8')
    ev=np.r_[va,te]
    row=dict(dataset=d,n_train=len(tr),n_valid=len(va),n_test=len(te),before_peak_mib=peak_mib())
    with threadpool_limits(limits=1,user_api='blas'):
        begin=perf_counter()
        cfg=fit.config(d,x,names,tr,'clean')
        row['schema_s']=perf_counter()-begin
        assert cfg==fit.js(fit.O/(d+'_clean_full.json'))
        keys=list(cfg['views'])
        row['views']=len(keys)
        def train(cs,ix,cfg,seed):
            mark=perf_counter()
            z=fit.features(x,names,ix,cs,cfg['stats'],measure=False)
            b=fit.new_model(z,y[ix],seed)
            return b,perf_counter()-mark
        b,row['all_fit_s']=train(list(cfg['stats']),tr,cfg,42)
        def predict(b,cs):
            u,q,o=fit.features(x,names,ev,cs,cfg['stats'])
            return b.inplace_predict(u).astype(float),q,o
        full=predict(b,list(cfg['stats']))[0]
        del b
        pieces=[];cost=0.
        for k,cs in cfg['views'].items():
            b,sec=train(cs,tr,cfg,42)
            cost+=sec
            pieces.append(predict(b,cs))
            del b
            gc.collect()
            fit.log(d,k,'fit in seconds',round(sec,3))
        row['views_fit_s']=cost
        p,q,o=[np.column_stack(t) for t in zip(*pieces)]
        # The learned rule additionally needs fresh out-of-fold fits and logistic models.
        # Redirect their intermediate outputs to a new temporary folder. Never reuse old fits.
        cache=tmp/'refit';cache.mkdir()
        fit.C=rules.C=cache
        rules.O=cache
        start=perf_counter()
        for i in range(3):
            fit.build(d,'clean',x,names,m,tr[fold!=i],tr[fold==i],'fold'+str(i),420+i)
        row['oof_s']=perf_counter()-start
        start=perf_counter()
        gate=rules.learn(d,keys,y[tr],fold)
        row['gate_s']=perf_counter()-start
        row['peak_mib']=peak_mib()
        row['learn_extra_s']=row['oof_s']+row['gate_s']
        # Recheck the predictions, validation choices and all held-out decisions after the run.
        ref=Path(__file__).resolve().parent
        with np.load(ref/'local'/d/'clean_full.npz') as a:
            assert np.array_equal(full,a['all'])
            assert all(np.array_equal(p[:,i],a[k]) and np.array_equal(q[:,i],a[k+'_q']) and
                       np.array_equal(o[:,i],a[k+'_o']) for i,k in enumerate(keys))
        par=fit.js(ref/'results'/('policy_'+d+'_clean.json'))
        h=rules.formula(q,keys,m.clock.to_numpy()[ev])
        l=rules.learned(gate,p,q,o,keys)
        prev=rules.learned(fit.js(ref/'results'/('gate'+d+'.json')),p,q,o,keys)
        row['gate_max_diff']=float(abs(l-prev).max())
        assert row['gate_max_diff']<1e-7
        choice=rules.policy(y[va],p,h,full,l)
        for method in ('All','FERF','Learned'):
            assert choice[method]==par['methods'][method],method
        w=choice['Learned']['w'];t=choice['Learned']['t']
        row['different']=int(np.count_nonzero((rules.fuse(p,l,w)>=t)!=(rules.fuse(p,prev,w)>=t)))
        assert not row['different']
        row['same_scores_and_choices']=1
        (tmp/(d+'.json')).write_text(json.dumps(row),encoding='utf8')
        fit.log('Refit matched',row)
def main():
    import csv
    here=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='fit_profile_') as temp:
        rows=[]
        for d in ('17','18','U'):
            child=Path(temp)/d;child.mkdir()
            subprocess.run([sys.executable,'-B',str(here/'training_cost.py'),d,str(child)],check=True)
            rows.append(json.loads((child/(d+'.json')).read_text(encoding='utf8')))
            with (here/'results'/'timing_training.csv').open('w',encoding='utf8',newline='') as h:
                writer=csv.DictWriter(h,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    if len(sys.argv)==3:run(sys.argv[1],Path(sys.argv[2]))
    else:main()
