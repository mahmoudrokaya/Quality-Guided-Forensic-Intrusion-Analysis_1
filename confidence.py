"""Check of the investigation confidence, Eq. (7), with lambda_1..lambda_4 = 0.25.

ROC-AUC with which the confidence C, and the probability margin alone, separate correct
from incorrect decisions of Full FERF. Needs the flow-level scores written by a complete
rerun, which are not distributed:
    python confidence.py <stratified/code> <code/science>
"""
import sys,os,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
out=[]
def evaluate(tag,y,P,R,w,t):
    s=(P*R*w).sum(1)/(R*w).sum(1);dec=s>=t;ok=dec==(y==1);act=w>0;p,r=P[:,act],R[:,act]
    margin=np.abs(2*s-1);agree=((p>=t)==dec[:,None]).mean(1)
    C=.25*margin+.25*agree+.25*r.mean(1)-.25*p.std(1)
    low=np.argsort(C,kind='stable')[:len(C)//10]
    out.append(dict(test=tag,flows=len(y),active_views=int(act.sum()),errors=int((~ok).sum()),auc_confidence=roc_auc_score(ok,C),
        auc_margin=roc_auc_score(ok,margin),errors_in_lowest_decile=(~ok)[low].sum()/(~ok).sum()))
A,Z=[Path(x).resolve() for x in sys.argv[1:3]]
here=Path(__file__).resolve().parent
V=['volume','temporal','transport','flags_errors','directional','general']
for d in('17','18'):
    z=np.load(A/f'scores_main{d}.npz');n=int(z['nval']);c=pd.read_csv(A/f'clean{d}.csv').set_index('method').loc['FERF'];ks=[k for k in V if k in z.files]
    P=np.stack([z[k][n:] for k in ks],1);clk=z['timing'][n:]
    R=np.stack([.35+.45*z[k+'_q'][n:]+.20*(clk if k=='temporal' else 1) for k in ks],1)
    evaluate('stratified_'+d,z['y'][n:].astype(int),P,R,np.array([c[k] for k in ks],float),c.threshold)
sys.path.insert(0,str(Z));os.chdir(Z)
from rules import *
for d in('17','18','U'):
    cfg=js(O/(d+'_clean_full.json'));keys=list(cfg['views']);m=js(O/('policy_'+d+'_clean.json'))['methods']['FERF']
    with np.load(C/('split'+d+'.npz')) as sp:te=sp['te'];val=len(sp['va'])
    x,names,meta=read(d);y=meta.y.to_numpy('int8')[te];clk=meta.clock.to_numpy()[te];del x
    p,q,o=[a[val:] for a in unpack(C/d/'clean_full.npz',keys)]
    evaluate('second_protocol_'+d,y,p,formula(q,keys,clk),np.array(m['w']),m['t'])
pd.DataFrame(out).to_csv(here/'confidence.csv',index=False)
print(pd.DataFrame(out).to_string())
