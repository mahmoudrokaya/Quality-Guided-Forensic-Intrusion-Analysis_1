"""Recompute the reported time summaries directly from individual observations."""
import json
from statistics import median,mean

def check(D,read,sub,one,near):
    sizes={'17':121687,'18':108707,'U':73649}
    methods={'All':'All','H':'FERF','L':'Learned','Direct':'FERF'}
    platform=json.loads((D/'timing_platform.json').read_text(encoding='utf-8-sig'))
    assert platform['warmups']==1 and platform['timed_rounds']==9 and platform['nthread']==2
    assert len(read('timing_trials'))==666 and len(read('timing_summary'))==74
    assert len(read('timing_decisions'))==1188 and len(read('timing_screen'))==44
    assert len(read('timing_pairs'))==162 and len(read('timing_pair_summary'))==6
    assert len(read('timing_fits'))==10 and len(read('timing_models'))==20
    for i in range(1,10):
        assert sorted(int(r['position']) for r in sub('timing_trials',trial=i))==list(range(1,75))

    def paired(d,m,n,whole):
        fl,sm,ms=('timing_pairs','timing_pair_summary','total_ms') if whole else ('timing_decisions','timing_screen','decision_ms')
        z=one(sm,dataset=d,method=m,n=n)
        a=sub(fl,dataset=d,method=m,n=n)
        at={(int(r['trial']),r['op']):r for r in a}
        assert len(at)==27 and int(z['trials'])==9
        ops=['plain','screen','frozen']
        t={k:[float(at[(i,k)][ms]) for i in range(1,10)] for k in ops}
        for k in ops:near(median(t[k]),z[k+'_ms'])
        for i in range(1,10):
            assert sorted(int(at[i,k]['order']) for k in ops)==[1,2,3]
            for k in ['plain','screen']:assert at[i,k]['different']=='0'
            assert at[i,'frozen']['different']==z['frozen_alert_changes']
            if whole:
                expected=one('timing_summary',dataset=d,method=m,n=n)['alerts']
                assert at[i,'plain']['alerts']==at[i,'screen']['alerts']==expected
        gates={int(x['gate_rows']) for x in a if x['op']=='screen'}
        assert len(gates)==1 and int(z['screen_alert_changes'])==0
        if n==sizes[d]:
            r=one('range'+d,method=methods[m],operating='selected')
            assert gates=={int(r['range_candidates'])} and z['frozen_alert_changes']==r['actual']
        if not whole:assert gates=={int(z['uncertain'])}
        diff=[q-p for p,q in zip(t['plain'],t['screen'])]
        for i,k in [(2,'paired_q1_ms'),(4,'paired_ms'),(6,'paired_q3_ms')]:near(sorted(diff)[i],z[k])
        assert sum(x<0 for x in diff)==int(z['screen_faster'])
        if whole:near(median([100*x/u for x,u in zip(diff,t['plain'])]),z['paired_change_pct'])

    for d,N in sizes.items():
        cfg=json.loads((D/(d+'_clean_full.json')).read_text(encoding='utf-8-sig'))
        for view,cols in dict(cfg['views'],all=cfg['stats']).items():
            ident=one('timing_models',dataset=d,view=view)
            assert int(ident['features'])==len(cols) and ident['rounds']=='96' and len(ident['sha256'])==64
        x=[i for i in [1000,5000,10000,25000,50000,75000,100000] if i<N]+[N]
        for m,k in methods.items():
            if m=='Direct' and d!='17':continue
            y=[]
            for n in x:
                rr=sub('timing_trials',dataset=d,method=m,n=n)
                z=one('timing_summary',dataset=d,method=m,n=n)
                assert sorted(int(r['trial']) for r in rr)==list(range(1,10)) and int(z['trials'])==9
                times=[float(r['total_ms']) for r in rr]
                for r,t in zip(rr,times):
                    assert t>0 and r['different']=='0' and float(r['score_error'])<1e-11
                    near(t,sum(float(r[f+'_ms']) for f in ['features','trees','finish']))
                    near(1000*n/t,r['flows_per_s'])
                    assert z['alerts']==r['alerts']
                for f in ('features','trees','finish'):
                    times_part=[float(r[f+'_ms']) for r in rr]
                    near(median(times_part),z[f+'_ms'])
                    near(median(100*a/b for a,b in zip(times_part,times)),z[f+'_pct'])
                for i,stat in [(2,'q1_ms'),(4,'median_ms'),(6,'q3_ms')]:near(sorted(times)[i],z[stat])
                y.append(median(times))
                near(n*1000/y[-1],z['flows_per_s']);near(1000*y[-1]/n,z['us_per_flow'])
                if n==N:
                    v=one('intact_'+d+'_clean',method=k)
                    assert int(z['alerts'])==int(v['TP'])+int(v['FP'])
                if m in ('H','L'):
                    paired(d,m,n,False)
                    if n==N:paired(d,m,n,True)
            f=one('timing_fits',dataset=d,method=m)
            assert [int(f[k]) for k in ['sizes','min_n','max_n']]==[len(x),x[0],N]
            a,b=mean(x),mean(y)
            slope=sum((i-a)*(j-b) for i,j in zip(x,y))/sum((i-a)**2 for i in x)
            intercept=b-a*slope
            err=[j-intercept-i*slope for i,j in zip(x,y)]
            near(slope*1000,f['slope_us_per_flow']);near(intercept,f['intercept_ms'])
            near(1-sum(e*e for e in err)/sum((i-b)**2 for i in y),f['r_squared'])
            near(max(map(abs,err)),f['max_abs_residual_ms'])
    print('Checked 666 timed batches, 1,188 decision-stage runs, 162 full-batch comparisons and all time fits.')
