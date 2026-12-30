"""Paired dependence-corrected partition sensitivity. No independence claim for outer folds."""
from feature_sets import *
from scipy.stats import t as student
def run():
    rows=[];averages=[]
    for d in ('17','18'):
        z=pd.read_csv(O/('repeated'+d+'.csv'))
        assert len(z)==500
        a=z.pivot(index=['repeat','fold'],columns='method',values='BA')
        for k,v in z.groupby('method'):
            assert len(v)==50
            averages.append(dict(dataset=d,method=k,BA=v.BA.mean(),sd=v.BA.std(),single=int((v.positive_weights==1).sum()),mean_changed=v.different.mean(),train=v.train.mean(),validation=v.validation.mean(),test=v.test.mean()))
        for k,base in [('FERF','Mean'),('FERFMulti','MeanMulti')]:
            g=z[z.method==k];h=z[z.method==base]
            ratio=(g.test/(g.train+g.validation)).mean()
            diff=a[k]-a[base];delta=diff.mean()
            se=diff.std()*np.sqrt(1/len(diff)+ratio);hw=student.ppf(.975,49)*se
            p=2*student.sf(abs(delta/se),49) if se>0 else 1. if delta==0 else 0.
            rows.append(dict(dataset=d,method=k,control=base,mean=delta,sd=diff.std(),ratio=ratio,SE=se,lo=delta-hw,hi=delta+hw,
                p=p,wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),changed_per_1000=1000*h.different.sum()/h.test.sum()))
    h=0.
    for i,row in enumerate(sorted(rows,key=lambda a:a['p'])):
        h=max(h,min(1.,(len(rows)-i)*row['p']));row['holm']=h
    pd.DataFrame(rows).to_csv(O/'contrast.csv',index=False)
    pd.DataFrame(averages).to_csv(O/'cv_means.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':run()

