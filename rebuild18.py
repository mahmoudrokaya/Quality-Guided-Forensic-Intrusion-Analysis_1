"""Recover sampled flow rows while retaining source offsets and checking the historical counts."""
from study import *
import clean_ops as ops
import io,hashlib,functools
class Seen:
    def __init__(self):self.keys=np.zeros(2**25,np.uint64)
    def keep_unique(self,dataframe,hash_columns):
        hashes=pd.util.hash_pandas_object(dataframe[hash_columns],index=False).to_numpy()
        assert not np.any(hashes==0)
        # Retain only the first occurrence in this chunk. Use open addressing across chunks.
        u,ix=np.unique(hashes,return_index=True)
        keep=np.zeros(len(dataframe),bool)
        addr=(u & (len(self.keys)-1)).astype(np.int64)
        while len(ix):
            found=self.keys[addr]
            avail=np.flatnonzero(found==0)
            if len(avail):
                j=avail[np.unique(addr[avail],return_index=True)[1]]
                self.keys[addr[j]]=u[j];keep[ix[j]]=True
            again=self.keys[addr]!=u
            ix=ix[again];u=u[again];addr=(addr[again]+1) % len(self.keys)
        return dataframe.loc[keep].copy(),int((~keep).sum())
def metadata():
    lines=(R/'counts18.txt').read_text(encoding='utf-8-sig')
    rec=re.findall(r'CSE-CIC-IDS2018 \| (.+?\.csv) \| chunk=(\d+) \| input=(\d+) \| output=(\d+) \| (cleaned_part_\d+\.csv\.gz)',lines)
    assert len(rec)==88
    r=pd.DataFrame(rec,columns=['source_file','chunk','input_rows','clean_rows','clean_file'])
    for c in r.columns[1:4]:r[c]=r[c].astype(int)
    assert r.clean_rows.sum()==15822253
    r['selected']=allocate_rows(r.clean_rows.tolist(),1000000)
    r['cleaned_part']=np.arange(1,len(r)+1)
    return r
def process():
    for name in ('normalize_label','binary_from_label'):setattr(ops,name,functools.lru_cache(maxsize=256)(getattr(ops,name)))
    out=R/'cache18';out.mkdir(exist_ok=True)
    rec=metadata();tracker=Seen()
    source_hashes={i["file"]:i["sha256"] for i in json.loads((R/"expected_sources18.json").read_text())}
    files=json.loads((R/'objects.json').read_text())
    nparts=0;offset=0
    for key,n,tag in files:
        f=R/'original18'/Path(key).name
        log('rebuild18','waiting for',f.name)
        assert f.is_file(), "Supply the ten official processed CSVs or run get18.py"
        with f.open('rb') as g:assert hashlib.file_digest(g,'sha256').hexdigest()==source_hashes[f.name]
        assert f.stat().st_size==n
        i=0
        for num,c in enumerate(ops.read_csv_chunks('CSE-CIC-IDS2018',f,200000,None),1):
            d=rec.iloc[nparts];nparts+=1
            assert (d.source_file,d.chunk,d.input_rows)==(f.name,num,len(c))
            frame,metrics,_=ops.clean_chunk('CSE-CIC-IDS2018',c,f,i,('label','class','attack','attack_cat','category'),tracker)
            assert len(frame)==d.clean_rows,(nparts,len(frame),d.clean_rows)
            assert np.array_equal(frame.source_row.to_numpy(),frame.index.to_numpy())
            i+=len(c)
            ix=np.random.RandomState(42+nparts).choice(len(frame),size=d.selected,replace=False)
            sample=frame.iloc[ix].copy()
            sample['row_in_part']=ix;sample['cleaned_part']=nparts
            for col in list(sample):
                if col in ('src_ip','dst_ip','flow_id','source_dataset','original_label'):sample.drop(columns=[col],inplace=True)
            sample.to_csv(out/('%03d.csv.gz'%nparts),index=False,compression={'method':'gzip','compresslevel':1})
            offset+=len(sample)
            for k,v in metrics.items():rec.loc[nparts-1,k]=v
            rec.loc[nparts-1,'embedded_headers']=int((frame.multiclass_label=='label').sum())
            rec.to_csv(R/'audit18.csv',index=False)
            log('rebuild18',nparts,f.name,offset,sample.multiclass_label.value_counts().to_dict())
            del c,frame,sample;gc.collect()
    assert offset==1000000
def finish():
    out=R/'cache18'
    files=sorted(out.glob('*.csv.gz'))
    assert len(files)==88
    names=[]
    meta=['source_file','source_row','cleaned_part','row_in_part','binary_label','multiclass_label','timestamp']
    for f in files:
        for c in pd.read_csv(f,nrows=0).columns:
            if c not in names+meta+['timing','split']:names.append(c)
    if 'check' in sys.argv:assert names==json.loads((R/'features18.json').read_text())
    else:(R/'features18.json').write_text(json.dumps(names))
    x=np.lib.format.open_memmap(R/('checkX18.npy' if 'check' in sys.argv else 'X18.npy'),dtype='float64',mode='w+',shape=(len(names),1000000))
    rows=[];start=0
    for f in files:
        s=pd.read_csv(f,low_memory=False)
        rows.append(s[meta])
        x[:,start:start+len(s)]=s.reindex(columns=names).apply(pd.to_numeric,errors='coerce').to_numpy(float).T
        start+=len(s)
    x.flush()
    m=pd.concat(rows,ignore_index=True);m['row_position']=np.arange(len(m))

    assert m.duplicated(['source_file','source_row']).sum()==0
    y=m.binary_label.to_numpy()
    tr,tv=train_test_split(np.arange(len(m)),test_size=.10+.20,stratify=y,random_state=42)
    va,te=train_test_split(tv,test_size=.2/(.1+.2),stratify=y[tv],random_state=42)
    for tag,z in zip(['train','validation','test'],[tr,va,te]):m.loc[z,'split']=tag
    assert len(te)==200001 and int(y[te].sum())==29691
    # Reproduce the default parsing error in the archived run solely as a diagnostic.
    m['timing']=pd.to_datetime(m.timestamp,errors='coerce',utc=True).notna().astype(float)
    if 'check' in sys.argv:
        ref=pd.read_csv(R/'source_rows18.csv.gz')
        original=np.load(R/'X18.npy',mmap_mode='r');assert x.shape==original.shape
        for i in range(len(x)):assert np.array_equal(x[i],original[i],equal_nan=True),i
        for k in m:
            assert np.array_equal(m[k].to_numpy(),ref[k].to_numpy()),k
        log('suppcheck','2018 matrix and provenance checked',x.shape)
    else:m.to_csv(R/'source_rows18.csv.gz',index=False,compression={'method':'gzip','compresslevel':2})
    log('rebuild18','Done',len(names),m.multiclass_label.value_counts().to_dict(),m.timing.value_counts().to_dict())
if __name__=='__main__':
    if 'finish' not in sys.argv:process()
    finish()
