"""Shared inputs, splits, alias handling, quantiles, outage blocks and scoring."""
from pathlib import Path
import os,sys,json,re,gc,hashlib,time
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
D=Path(__file__).resolve().parent
R=D.parent
A=R.parent/'cic17'
C=D/'local';C.mkdir(exist_ok=True)
O=D/'results';O.mkdir(exist_ok=True)
def log(*a):
    print(time.strftime('%H:%M:%S'),*a,flush=True)
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def store(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def blocks(d,cols):
    if d=='U':
        candidates={'timing':'dur sinpkt dinpkt sjit djit tcprtt synack ackdat rate sload dload',
        'reverse':'dpkts dbytes dttl dload dloss dinpkt djit dtcpb dwin dmean',
        'counters':'spkts dpkts sbytes dbytes rate sload dload sloss dloss smean dmean response_body_len'}
        return {k:[c for c in cols if c in v.split()] for k,v in candidates.items()}
    return dict(timing=[c for c in cols if re.search('iat|duration|active|idle|_s$',c)],
        reverse=[c for c in cols if re.search('bwd|backward',c)],
        counters=[c for c in cols if re.search('packet|pkt|byte|byt|totlen|length|_len|seg_size',c) and not re.search('header|iat|idle|active',c)])
def groups(d,cols):
    if d=='U':
        matches={'volume':'spkts dpkts sbytes dbytes rate sload dload sloss dloss smean dmean response_body_len',
        'temporal':'dur sinpkt dinpkt sjit djit tcprtt synack ackdat',
        'transport':'sttl dttl swin dwin stcpb dtcpb tcprtt synack ackdat is_sm_ips_ports',
        'service':'trans_depth response_body_len is_ftp_login ct_ftp_cmd ct_flw_http_mthd',
        'directional':'spkts dpkts sbytes dbytes sttl dttl sload dload sloss dloss sinpkt dinpkt sjit djit swin dwin stcpb dtcpb smean dmean',
        'context':'ct_srv_src ct_state_ttl ct_dst_ltm ct_src_dport_ltm ct_dst_sport_ltm ct_dst_src_ltm ct_src_ltm ct_srv_dst'}
        ans={k:[c for c in cols if c in v.split()] for k,v in matches.items()}
        assert set(cols)==set().union(*ans.values())
    else:
        toks={'volume':'byte packet length len load rate total mean avg min max std',
        'temporal':'duration dur iat active idle time jitter','transport':'protocol proto service state port sport dport window header',
        'flags_errors':'flag fin syn rst psh urg ece cwr error loss retrans','directional':'fwd forward bwd backward source destination src dst inbound outbound'}
        ans={k:[c for c in cols if any(t in c for t in v.split()) or (k=='flags_errors' and 'ack' in c.split('_'))] for k,v in toks.items()}
        rem=[c for c in cols if all(c not in v for v in ans.values())]
        if rem:ans['general']=rem
    return {k:sorted(v) for k,v in ans.items() if len(v)>1}
def read(d):
    if d=='U':
        if not (C/'unsw.npy').exists():
            frames=[]
            for key,n,sha in [('training',175341,'bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa'),('testing',82332,'734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559')]:
                p=D/(key+'.csv')
                if not p.exists():
                    import requests
                    url='https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/resolve/6f5f54594dfc80c84264aec4c7cc3d9b162f1e2f/UNSW_NB15_'+key+'-set.csv'
                    f=requests.get(url,timeout=120);f.raise_for_status();p.write_bytes(f.content)
                assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
                m=pd.read_csv(p,low_memory=False);assert len(m)==n
                frames.append(m)
            m=pd.concat(frames,ignore_index=True)
            names=[k for k in m if k not in ('id','label','attack_cat','proto','service','state')]
            mat=m[names].to_numpy(dtype=np.float32).T.copy();mat[~np.isfinite(mat)]=np.nan
            assert len(names)==39
            store(C/'unsw.json',names)
            y=m.label.to_numpy(np.int8)
            split=np.full(len(y),2,dtype=np.int8)
            tr,va=train_test_split(np.arange(175341),test_size=.2,stratify=y[:175341],random_state=42)
            split[tr]=0;split[va]=1
            m=pd.DataFrame(dict(y=y,family=m.attack_cat.str.strip().str.lower(),capture=np.where(np.arange(len(y))<175341,'development','test'),part=split,clock=.5))
            assert ((m.family!='normal').to_numpy()==y).all()
            m.to_csv(C/'unsw_meta.csv',index=False);np.save(C/'unsw.npy',mat)
        names=js(C/'unsw.json');m=pd.read_csv(C/'unsw_meta.csv');x=np.load(C/'unsw.npy',mmap_mode='r')
    else:
        rnd=d.startswith('r');year=d[-2:]
        if year=='17':
            names=js(A/'scratch/features.json')
            x=np.load(A/'scratch/X.npy' if rnd else R/'day17.npy',mmap_mode='r')
            if rnd:
                m=pd.read_csv(A/'source_rows.csv.gz',usecols=['binary_label','source_file','split'])
                m['multiclass_label']=pd.read_csv(A/'ordered_sample.csv.gz',usecols=['multiclass_label']).multiclass_label
            else:
                m=pd.read_csv(R/'day17.csv.gz',usecols=['binary_label','source_file','multiclass_label'])
                day=m.source_file.str.split('-',n=1).str[0];m['part']=np.select([day=='Friday',day=='Thursday'],[2,1],0)
            m['clock']=.5
        else:
            names=js(R/'features18.json');x=np.load(R/'X18.npy',mmap_mode='r')
            m=pd.read_csv(R/'source_rows18.csv.gz',usecols=['binary_label','source_file','multiclass_label','timestamp','split'])
            date=pd.to_datetime(m.source_file.str.extract(r'(\d\d-\d\d-2018)',expand=False),format='%d-%m-%Y')
            assert not date.isna().any()
            m['part']=np.select([date>='2018-02-28',date>='2018-02-22'],[2,1],0)
            m['clock']=(pd.to_datetime(m.pop('timestamp'),format='%d/%m/%Y %H:%M:%S',errors='coerce').dt.normalize()==date).astype(float)
        if rnd:m['part']=m.split.map({'train':0,'validation':1,'test':2}).astype('int8')
        m=m.rename(columns={'binary_label':'y','multiclass_label':'family','source_file':'capture'})[['y','family','capture','part','clock']]
        assert (m.family!='label').all() and (m.family!='benign').eq(m.y.astype(bool)).all()
    for k in ('family','capture'):m[k]=m[k].astype('category')
    assert x.shape==(len(names),len(m))
    return x,names,m
def config(d,x,names,tr,mode='clean'):
    # Equal training vectors are confirmed element by element before merging.
    stats={};alias={};buckets={};before=[];eliminated=[]
    for j,c in enumerate(names):
        if c=='src_port' and mode not in ('port','raw'):continue
        v=x[j,tr].astype(np.float32);v[~np.isfinite(v)]=np.nan;v[v==0]=0
        if np.isnan(v).all() or np.nanmin(v)==np.nanmax(v):
            eliminated.append(c);continue
        before.append(c)
        key=hashlib.sha256(v.data).digest()
        if mode not in ('raw','copies') and key in buckets:
            k=buckets[key];u=x[names.index(k),tr].astype(np.float32);u[~np.isfinite(u)]=np.nan
            assert np.array_equal(v,u,equal_nan=True)
            alias[c]=k;continue
        buckets[key]=c
        stats[c]=np.nanquantile(v,[.01,.5,.99]).tolist()
    def collapse(mapping):
        return {k:sorted(set(alias.get(a,a) for a in v)) for k,v in mapping.items()}
    views=collapse(groups(d,before));loss=collapse(blocks(d,before))
    assert all(len(v)>0 for v in views.values())
    return dict(stats=stats,aliases=alias,constant=eliminated,views=views,blocks=loss,mode=mode)
def fingerprint(x,names,cols):
    h=[]
    for start in range(0,x.shape[1],24000):
        mat=np.stack([x[names.index(k),start:start+24000] for k in cols],axis=1).astype('float32')
        mat[mat==0]=0;mat[~np.isfinite(mat)]=np.nan
        h.append(pd.util.hash_pandas_object(pd.DataFrame(mat),index=False).to_numpy())
    return np.concatenate(h)
def split(d,x,names,m):
    file=C/('split'+d+'.npz')
    if file.exists():
        b=np.load(file);return [b[k] for k in ['tr','va','te','fold']]
    a,b,c=[np.flatnonzero(m.part.to_numpy()==i) for i in range(3)]
    cfg=config(d,x,names,a)
    h=fingerprint(x,names,list(cfg['stats']))
    val=b[~np.isin(h[b],h[a])];test=c[~np.isin(h[c],h[np.r_[a,b]])]
    assert not np.isin(h[val],h[a]).any() and not np.isin(h[test],h[np.r_[a,val]]).any()
    fold=(h[a]%3).astype('int8')
    rec=[]
    for part,old,new in [('training',a,a),('validation',b,val),('test',c,test)]:
        y=m.y.to_numpy()[new]
        assert len(np.unique(y))==2
        rec.append(dict(part=part,original=len(old),retained=len(new),positive=int(y.sum()),distinct=len(np.unique(h[new])),sources=int(m.capture.iloc[new].nunique())))
    pd.DataFrame(rec).to_csv(O/('split'+d+'.csv'),index=False)
    np.savez(file,tr=a,va=val,te=test,fold=fold)
    log('split',d,rec,'folds',np.bincount(fold),'aliases',cfg['aliases'])
    return a,val,test,fold
def features(x,names,idx,cs,stats,missing=None,measure=True):
    z=np.empty((len(idx),len(cs)),dtype='float32',order='F')
    if measure: n=np.zeros(len(idx));g=n.copy()
    for j,c in enumerate(cs):
        k=names.index(c);v=x[k,idx].astype('float32')
        low,med,hi=stats[c];bad=~np.isfinite(v)
        if missing is not None:
            if isinstance(missing,set):
                if c in missing:bad[:]=True
            else:bad|=missing[k]
        if measure:n+=bad;g+=bad|((v>=low)&(v<=hi))
        v[bad]=med;z[:,j]=v
    if not measure:return z
    o=1-n/len(cs)
    return z,.5*o+.35*g/len(cs)+.15,o

