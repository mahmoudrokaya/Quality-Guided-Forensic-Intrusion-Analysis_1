"""Convert rebuilt CICIDS2017 parts into the ordered analysis matrix and a private local row map."""
from study import *
import gzip,io
def make(check=False):
    root=A/'scratch';root.mkdir(exist_ok=True)
    parts=pd.read_csv(A/'part_audit.csv')
    labels=[];records=[];start=0
    for num,n in enumerate(allocate_rows(parts.clean_rows.tolist(),1000000),1):
        info=parts.iloc[num-1]
        with gzip.open(A/'cleaned'/info.clean_file,'rb') as g:head=g.readline();lines=g.readlines()
        assert len(lines)==info.clean_rows
        idx=np.random.RandomState(42+num).choice(len(lines),size=n,replace=False)
        d=pd.read_csv(io.BytesIO(head+b''.join(lines[k] for k in idx)),low_memory=False)
        d['row_in_part']=idx;d['cleaned_part']=num
        cols=d.columns[6:-2].tolist()
        if num==1:
            names=cols
            if check:
                x=np.load(root/'X.npy',mmap_mode='r')
                assert json.loads((root/'features.json').read_text())==cols
            else:
                x=np.lib.format.open_memmap(root/'X.npy',dtype='float64',mode='w+',shape=(len(names),1000000))
                (root/'features.json').write_text(json.dumps(names))
        assert cols==names and len(cols)==78
        values=d[cols].to_numpy('float64').T
        if check:assert np.array_equal(values,x[:,start:start+n],equal_nan=True)
        else:x[:,start:start+n]=values
        start+=n
        records.append(d[['source_file','source_row','cleaned_part','row_in_part','binary_label','multiclass_label']])
    m=pd.concat(records,ignore_index=True);m['row_position']=np.arange(len(m))
    y=m.binary_label.to_numpy()
    tr,tv=train_test_split(np.arange(len(m)),test_size=.10+.20,stratify=y,random_state=42)
    va,te=train_test_split(tv,test_size=.2/(.1+.2),stratify=y[tv],random_state=42)
    for name,ix in zip(['train','validation','test'],(tr,va,te)):m.loc[ix,'split']=name
    assert m.duplicated(['source_file','source_row']).sum()==0 and len(te)==200001 and y[te].sum()==33712
    if check:
        old=pd.read_csv(A/'source_rows.csv.gz')
        for col in m:
            if col in old:assert np.array_equal(old[col].to_numpy(),m[col].to_numpy()),col
        print('Check passed for all 78M predictors and the ordered source and split fields.')
    else:
        x.flush();m.to_csv(A/'source_rows.csv.gz',index=False,compression='gzip')
        m[['multiclass_label']].to_csv(A/'ordered_sample.csv.gz',index=False,compression='gzip')
if __name__=='__main__':make('check' in sys.argv)
