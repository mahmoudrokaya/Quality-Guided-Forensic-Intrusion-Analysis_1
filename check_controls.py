"""Aggregate checks for the cutoff study. Rebuild scores for an independent sweep with run.py controls."""
from itertools import product
def verify(D,read,sub,one,near,sizes):
    total=0
    for d in ['17','18','U']:
        n,p=sizes[d][:2];neg=n-p
        def ba(fp,fn):return 1-(int(fp)/neg+int(fn)/p)/2
        pairs=[('H','FERF','Mean'),('L','Learned','LearnMean')]
        for tag,method,base in pairs:
            a=one('intact_'+d+'_clean',method=method)
            b=one('intact_'+d+'_clean',method=base)
            g=one('cutoff_moves'+d,rule=tag)
            z=one('optimal_cut'+d,rule=tag)
            near(g['BA_a'],a['BA']);near(g['BA_f'],b['BA'])
            near(float(g['BA_a'])-float(g['BA_f']),g['delta'])
            assert int(g['added'])+int(g['removed'])==int(z['changed'])==int(g['flips'])
            assert int(g['added'])-int(g['removed'])==int(a['FP'])+int(a['TP'])-int(b['TP'])-int(b['FP'])
            assert int(z['minimum'])==int(g['residual'])<=int(g['flips'])
            assert int(z['minimum'])>=abs(int(z['adaptive_alerts'])-int(z['best_frozen_count']))
            assert int(z['minimum'])==int(z['rounded6'])==int(z['rounded10'])
            for label,src in [(tag,a),('Frozen'+tag,b)]:
                for r in sub('ranking'+d,rule=label):
                    near(r['auc'],src['AUC'],1e-8)
                    assert 0<=float(r['avg_tpr01'])<=float(r['tpr01'])+1e-12
                    if r['selection']=='cap':assert float(r['val_fpr'])<=.0100000001
            for sel in ['grid','distinct','cap']:
                entry=one('ranking'+d,rule=tag,selection=sel)
                near(entry['BA'],one('cutoffs'+d,method=method,operating=sel)['BA'])
                assert 0<=float(one('ranking'+d,rule='Stack',selection=sel)['BA'])<=1
            for pol in ('fixed','reselected'):
                for c in ('0.1','0.25','0.5'):
                    comp=one('component'+d,policy=pol,component=c)
                    if c=='0.5':
                        near(comp['BA'],one('intact_'+d+'_clean',method='Learned')['BA'])
                        assert int(comp['vs_L'])==0
            runs=sub('crossed'+d,rule=tag)
            assert len(runs)==25 and {(int(x['seed']),int(x['mixture'])) for x in runs}==set(product(range(42,47),repeat=2))
            for r in runs:
                near(r['adaptive'],ba(r['FP_a'],r['FN_a']))
                near(r['frozen'],ba(r['FP_f'],r['FN_f']))
                near(r['delta'],float(r['adaptive'])-float(r['frozen']))
                assert 0<=int(r['residual'])<=int(r['flips'])<=n
                if int(r['active'])==1:assert int(r['flips'])==0
                if r['seed']==r['mixture']=='42':
                    near(r['adaptive'],a['BA']);near(r['frozen'],b['BA'])
                    near(r['fine_a'],one('ranking'+d,rule=tag,selection='distinct')['BA'])
                    near(r['fine_f'],one('ranking'+d,rule='Frozen'+tag,selection='distinct')['BA'])
                    assert r['residual']==g['residual']
                if d=='18' and tag=='H' and r['mixture']=='42':
                    near(r['adaptive'],one('port_seeds',method='FERF',seed=r['seed'],mode='clean')['BA'])
                total+=1
            for block,rate in [('timing','1.0'),('reverse','1.0'),('counters','1.0'),('random','0.5')]:
                find=dict(loss=block,rate=rate,information='native')
                u=one('field_summary'+d,method=method,**find)
                f=one('field_summary'+d,method=base,**find)
                near(float(u['BA'])-float(f['BA']),f['delta'])
                rows=sub('field_loss'+d,method=base,**find)
                near(sum(int(r['changed']) for r in rows)/len(rows),f['changed'])
            if d!='17':
                grid=sub('sweep'+d,rule=tag)
                assert len(grid)==999 and len([u for u in grid if u['selected']=='1'])==1
                ref=sub('thresholds',dataset=d,method=method)
                for u,t in zip(grid,ref,strict=True):
                    assert int(u['n'])==n and 0<=int(u['minimum'])<=int(u['changed'])==int(t['changed'])
                    near(u['threshold'],t['threshold'])
                    if u['selected']=='1':assert int(u['minimum'])==int(z['minimum'])
        for row in read('quality_counts'+d):
            assert int(row['entries'])==int(row['n'])*int(row['fields'])
            assert 0<=int(row['missing'])<=int(row['entries'])
        assert len(read('quality_counts'+d))==3*len(read('risk_'+d+'_clean'))
    print('Verified',total,'paired seed settings, 3996 threshold comparisons and the new controls.')

    for d in ['17','18','U']:
        for tag,method,base in [('H','FERF','Mean'),('L','Learned','LearnMean')]:
            for block in ['timing','reverse','counters']:
                for ref in ['matched','intact']:
                    rec=one('block_controls'+d,loss=block,rule=tag,reference=ref)
                    def old(name):
                        return one('field_loss'+d,loss=block,information='native',method=name,rate='1.0')
                    near(rec['shared_a'],old(method)['BA'])
                    near(rec['diff'],float(rec['shared_a'])-float(rec['shared_f']))
                    near(rec['own_delta'],float(rec['own_a'])-float(rec['own_f']))
                    assert 0<=int(rec['split_tie'])<=int(rec['minimum'])<=int(rec['flips'])
                    if int(rec['alerts']):near(rec['ratio'],int(rec['minimum'])/int(rec['alerts']))
                    if ref=='intact':
                        near(rec['shared_f'],old(base)['BA'])
                        assert int(rec['flips'])==int(old(base)['changed'])
                        assert float(rec['cut'])==float(one('intact_'+d+'_clean',method=method)['threshold'])
            for setting,suffix in [('primary',''),('cap','Cap'),('fine','Fine')]:
                rr=one('disagreement'+d,rule=tag,setting=setting)
                zz=one('cutoff_moves'+d,rule=tag+suffix)
                assert rr['minimum']==zz['residual'] and rr['flips']==zz['flips']
                if int(rr['alerts']):near(rr['ratio'],int(rr['minimum'])/int(rr['alerts']))
                assert int(rr['split_tie'])<=int(rr['minimum'])
            for coef,suffix in [('arithmetic',''),('geometric','Geo')]:
                rr=one('block_controls'+d,rule=tag,loss='intact',reference=coef)
                zz=one('cutoff_moves'+d,rule=tag+suffix)
                near(rr['diff'],zz['delta'])
                assert rr['minimum']==zz['residual'] and rr['flips']==zz['flips']
            u=one('crossed'+d,seed=42,mixture=42,rule=tag)
            for k,q in [('a',tag),('f','Frozen'+tag)]:
                h=one('ranking'+d,rule=q,selection='distinct')
                near(h['tpr01'],u['tpr_'+k])
                near(h['avg_tpr01'],u['avg_'+k])
                x0,x1,y0,y1=[float(h[j]) for j in ['fpr_left','fpr_right','rec_left','rec_right']]
                assert x0<=.01<x1
                near(y0+(.01-x0)*(y1-y0)/(x1-x0),h['tpr01'])
            for r in sub('crossed'+d,rule=tag):
                for k in ['a','f']:assert 0<=float(r['avg_'+k])<=float(r['tpr_'+k])+1e-12<=1.0000001
    print('Verified 36 paired field-loss references, normalized disagreement and the ROC interpolation checks.')
