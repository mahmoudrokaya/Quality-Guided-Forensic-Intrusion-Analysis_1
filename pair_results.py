"""Summaries of end-to-end implementation comparisons on full test batches."""
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent/'results'
def main():
    f=pd.read_csv(D/'timing_pairs.csv',dtype={'dataset':str},float_precision='round_trip')
    assert len(f)==162
    rows=[]
    for (d,method,n),g in f.groupby(['dataset','method','n']):
        assert not g[g.op!='frozen'].different.any()
        t=g.pivot(index='trial',columns='op',values='total_ms')
        assert len(t)==9
        diff=t.screen-t.plain
        rows.append(dict(dataset=d,method=method,n=n,trials=len(t),plain_ms=t.plain.median(),screen_ms=t.screen.median(),
          frozen_ms=t.frozen.median(),paired_ms=diff.median(),paired_q1_ms=diff.quantile(.25),paired_q3_ms=diff.quantile(.75),
          paired_change_pct=(100*diff/t.plain).median(),screen_faster=int((diff<0).sum()),
          screen_alert_changes=g[g.op=='screen'].different.max(),frozen_alert_changes=g[g.op=='frozen'].different.max()))
    q=pd.DataFrame(rows);q.to_csv(D/'timing_pair_summary.csv',index=False)
    print(q.iloc[:,:12].round(2).to_string(index=False))
if __name__=='__main__':main()

