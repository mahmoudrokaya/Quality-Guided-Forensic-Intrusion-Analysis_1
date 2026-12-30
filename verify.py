"""Check the article's aggregate outputs using only the Python standard library."""
from pathlib import Path
from statistics import mean,stdev
from functools import lru_cache
import csv,math,sys,hashlib,json
if not __debug__:raise RuntimeError('Use Python without -O to enable checks.')
B=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else B/'reference'
if D==B/'reference' and (B/'SHA256SUMS.txt').is_file():
    for s in (B/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        dig,name=s.split('  ',1);f=(B/name).resolve()
        assert f.is_relative_to(B) and hashlib.sha256(f.read_bytes()).hexdigest()==dig,name
    print('Archive checksums verified.')
@lru_cache(None)
def read(file):
    with (D/(file+'.csv')).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def sub(file,**kw):return [r for r in read(file) if all(r[k]==str(v) for k,v in kw.items())]
def one(file,**kw):
    a=sub(file,**kw);assert len(a)==1,(file,kw,len(a));return a[0]
def near(x,y,tol=1e-10):
    assert math.isclose(float(x),float(y),abs_tol=tol,rel_tol=tol),(x,y)
def nums(row,*ks):return [int(row[k]) for k in ks]
verified=0
for q in D.glob('*.csv'):
    for r in read(q.stem):
        if not all(k in r for k in ['TP','TN','FP','FN','BA']):continue
        tp,tn,fp,fn=nums(r,'TP','TN','FP','FN')
        assert min(tp,tn,fp,fn)>=0
        near(r['BA'],.5*(tp/(tp+fn)+tn/(tn+fp)))
        near(r['FPR'],fp/(tn+fp));near(r['recall'],tp/(tp+fn))
        if 'F1' in r:near(r['F1'],2*tp/(2*tp+fp+fn))
        if 'fixed_by_actual' in r:assert sum(nums(r,'broken_by_actual','fixed_by_actual'))==int(r['changed'])
        if 'reference_correct' in r:assert sum(nums(r,'reference_wrong','reference_correct'))==int(r['changed'])
        verified+=1
assert verified>5000
print('Recomputed metrics from',verified,'confusion matrices.')
def check_summary(src,dst,keys):
    for z in read(dst):
        a=sub(src,**{k:z[k] for k in keys})
        assert len(a)==int(z['trials'])
        for name in ('BA','delta','FPR','recall','changed'):
            if name in z:near(z[name],mean(float(j[name]) for j in a))
        if len(a)==30 and 'delta_low' in z:
            vals=[float(j['delta']) for j in a];hw=2.045229642132703*stdev(vals)/math.sqrt(30)
            near(z['delta_low'],mean(vals)-hw);near(z['delta_high'],mean(vals)+hw)
sizes={'17':(121687,43966,8,60,0,0,0),'18':(108707,26547,7,61,872,9835,29128),'U':(73649,38128,1,38,8,2515,1719)}
for d,(n,att,dup,cols,f1,f2,rangeh) in sizes.items():
    z=one('split'+d,part='test');assert nums(z,'retained','positive')==[n,att]
    schema=json.loads((D/(d+'_clean_full.json')).read_text())
    assert len(schema['aliases'])==dup and len(schema['stats'])==cols and 'src_port' not in schema['stats']
    assert sum(int(x['different']) for x in sub('aliases'+d,partition='train'))==0
    for k in ('All','Equal','Global','FERF','Learned'):
        r=one('intact_'+d+'_clean',method=k)
        assert sum(nums(r,'TP','FN'))==att and sum(nums(r,'TN','FP'))==n-att
        near(r['BA'],one('cutoffs'+d,method=k,operating='grid')['BA'])
        fam=sub('family_'+d+'_clean',method=k)
        assert sum(int(x['support']) for x in fam)==n and sum(int(x['alerts']) for x in fam)==sum(nums(r,'TP','FP'))
        assert float(r['cap_valid'])<=.010000001
        for info in ['native','declared']:
            u=one('field_loss'+d,method=k,loss='intact',information=info)
            near(r['BA'],u['BA'])
    for k,ref in [('FERF','Mean'),('Learned','LearnMean'),('FERFMulti','MeanMulti'),('LearnedMulti','LearnMeanMulti')]:
        a=one('intact_'+d+'_clean',method=k);b=one('intact_'+d+'_clean',method=ref)
        s=one('dependence'+d,method=k,capture='pooled')
        near(a['BA'],s['BA']);near(b['BA'],s['mean_BA'])
        assert b['changed']==s['changed']==one('thresholds',dataset=d,method=k,selected=1)['changed']
        assert int(s['changed'])<=int(s['possible'])
        r=one('range'+d,method=k,operating='selected')
        if k=='FERF':assert nums(r,'actual','range_candidates')==[f1,rangeh]
        if k=='Learned':assert int(r['actual'])==f2
        for op in ['selected','all_validation_scores','one_percent']:
            row=one('range'+d,method=k,operating=op)
            chk=one('stability'+d,method=k,operating=op)
            assert sum(nums(row,'always_alert','never_alert','range_candidates'))==n
            assert row['actual']==chk['changed'] and row['direct_candidates']==chk['eligible']
            assert int(row['actual'])<=int(row['intersection'])<=min(nums(row,'range_candidates','direct_candidates'))
            assert abs(float(chk['delta']))<=float(chk['flip_bound'])+1e-12<=float(chk['label_bound'])+2e-12
            near(chk['delta'],float(chk['BA'])-float(chk['base_BA']))
        assert len(sub('permutations'+d,method=k))==100
    assert int(one('channels'+d,channel='scores',selection='same')['differences_to_full'])=={'17':0,'18':2,'U':48}[d]
    assert len(read('baselines'+d))==12
    for row in read('baselines'+d):
        fam=sub('baseline_families'+d,model=row['model'],operating=row['operating'])
        assert sum(int(x['alerts']) for x in fam)==sum(nums(row,'TP','FP'))
        assert sum(int(x['n']) for x in fam)==n
    for src,dst,ks in [('positive','positive_summary',['method']),('permutations','shuffle_summary',['method']),
                       ('outages','outage_summary',['method','policy','rate']),('field_loss','field_summary',['loss','rate','information','method']),
                       ('penalty_trials','penalties',['method','penalty'])]:
        check_summary(src+d,dst+d,ks)
    print(d,'paired controls, range bounds, baselines, loss and permutation summaries verified.')
for d in ['17','18']:
    for k,h in [('FERF','Mean'),('FERFMulti','MeanMulti')]:
        def a(tag):return {(v['repeat'],v['fold']):v for v in sub('repeated'+d,method=tag)}
        actual,control=a(k),a(h)
        assert actual.keys()==control.keys() and len(actual)==50
        dif=[float(x['BA'])-float(control[i]['BA']) for i,x in actual.items()]
        ratio=mean(int(z['test'])/sum(nums(z,'train','validation')) for z in actual.values())
        se=stdev(dif)*math.sqrt(1/len(dif)+ratio)
        c=one('contrast',dataset=d,method=k)
        near(c['mean'],mean(dif));near(c['SE'],se);near(c['lo'],mean(dif)-2.0095752371292397*se)
        near(c['hi'],mean(dif)+2.0095752371292397*se);near(c['holm'],1.)
for seed in range(42,47):
    a=one('port_seeds',method='FERF',mode='clean',seed=seed)
    b=one('port_seeds',method='FERF',mode='port',seed=seed)
    assert (a['active'],b['active'],b['top'])==('6','1','transport')
    assert float(a['valid_BA'])<float(b['valid_BA']) and float(a['BA'])>float(b['BA'])
from check_controls import verify as verify_controls
verify_controls(D,read,sub,one,near,sizes)
from check_timing import check
check(D,read,sub,one,near)
assert len(read('timing_training'))==3
for d in ('17','18','U'):
    v=one('timing_training',dataset=d)
    for part,tag in zip(('training','validation','test'),('train','valid','test')):
        assert v['n_'+tag]==one('split'+d,part=part)['retained']
    assert int(v['views'])==len(sub('timing_models',dataset=d))-1
    assert float(v['peak_mib'])>=float(v['before_peak_mib'])>0
    assert all(float(v[k])>0 for k in ('all_fit_s','views_fit_s','schema_s','gate_s','oof_s'))
    near(v['learn_extra_s'],float(v['oof_s'])+float(v['gate_s']))
    assert v['same_scores_and_choices']=='1' and v['different']=='0' and float(v['gate_max_diff'])<1e-7
for name in ('threshold','ports','outages','scalability'):assert (D/(name+'.png')).read_bytes().startswith(b'\x89PNG')
print('Checks passed for 304,043 test flows, 100 repeated fits, five seed pairs and the three refits and all four figures.')

