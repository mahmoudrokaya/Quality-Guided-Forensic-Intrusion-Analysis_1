from study import *
import gzip,io
def fresh17():
    names=json.loads((A/'scratch/features.json').read_text())
    m=pd.read_csv(A/'source_rows.csv.gz')
    sizes=pd.read_csv(A/'part_audit.csv').clean_rows.tolist()
    s=pd.read_csv(A/'part_audit.csv');records=[]
    mat=np.lib.format.open_memmap(R/'day17.npy',mode='w+',dtype='float64',shape=(len(names),500000))
    start=0
    for i,n in enumerate(allocate_rows(sizes,500000),1):
        with gzip.open(A/'cleaned'/('cleaned_part_%05d.csv.gz'%i),'rb') as g:head=g.readline();lines=g.readlines()
        assert len(lines)==sizes[i-1]
        old=m.loc[m.cleaned_part==i,'row_in_part'].to_numpy()
        remaining=np.setdiff1d(np.arange(len(lines)),old)
        picked=np.random.default_rng(73000+i).choice(remaining,n,replace=False)
        assert len(np.intersect1d(old,picked))==0
        f=pd.read_csv(io.BytesIO(head+b''.join(lines[k] for k in picked)),low_memory=False)
        mat[:,start:start+n]=f[names].to_numpy(float).T
        records.append(f[['source_file','source_row','binary_label','multiclass_label']].copy())
        del f,lines;start+=n
    assert start==500000
    mat.flush()
    rows=pd.concat(records,ignore_index=True)
    assert len(rows.merge(m[['source_file','source_row']],on=['source_file','source_row']))==0
    rows['timing']=.5
    rows.to_csv(R/'day17.csv.gz',index=False,compression={'method':'gzip','compresslevel':2})
    log('day17','Confirmed 500000 disjoint rows.')

if __name__=='__main__':fresh17()
