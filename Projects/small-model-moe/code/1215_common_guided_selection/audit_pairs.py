"""Independent recomputation from row order, input identities and saved scores."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from data import CODE,DEV,write

def audit(root):
    findings=[]
    for seed in DEV:
        work=root/'dev'/str(seed)/'U'
        df=pd.read_parquet(work/'retrieval.parquet')
        for panel in ('regular','rare'):
            d=df[df.panel==panel].reset_index(drop=True)
            x=np.load(root.parent/'inputs/dev'/str(seed)/(panel+'.npz'))['x']
            n=len(x)
            idx=np.arange(n)
            orig=idx[idx%8<4]
            twin=orig+4
            s3=d[[f's3_{i}' for i in range(4)]].values
            s4=d[[f's4_{i}' for i in range(4)]].values
            target=d.target.to_numpy()
            same_b=x[:,2:33:8]==x[idx,2+8*target,None]
            same_o=x[:,4:33:8]==x[:,37,None]
            assert ((same_b & same_o).sum(1)==1).all()
            assert np.array_equal((same_b & same_o).argmax(1),target)
            assert np.array_equal(x[idx,CODE[target]],d.y)
            assert np.array_equal(target[idx^4],d.opposite)
            assert (same_o.sum(1)==2).all()
            choose=lambda mask:np.where(mask,s4,-np.inf).argmax(1)
            group_s=np.where(same_b,(s3*same_b).sum(1)[:,None],(s3*~same_b).sum(1)[:,None])
            group=group_s==group_s.max(1,keepdims=True)
            flat=s3>=np.sort(s3,axis=1)[:,2,None]
            assert (flat.sum(1)==2).all() and (group.sum(1)==2).all()
            for mask,a in [(same_b,'O'),(flat,'F'),(group,'G')]:
                assert np.array_equal(choose(mask),d[a+'_row'])
                assert np.array_equal((mask*2**np.arange(4)).sum(1),d[a+'_mask'])
            selected=choose(same_o)
            changed=selected[orig]!=selected[twin]
            good=selected==target
            both=good[orig]&good[twin]
            ans=d.raw_pred.to_numpy()==d.y.to_numpy()
            findings.append(dict(seed=seed,panel=panel,n=n,pairs=len(orig),given_item_hits=int(good.sum()),
                given_item_rate=float(good.mean()),given_item_changed=int(changed.sum()),
                given_item_both=int(both.sum()),given_branch_hits=int((choose(same_b)==target).sum()),
                group_changed=int((group[orig]!=group[twin]).any(1).sum()),
                both_answers=int((ans[orig]&ans[twin]).sum())))
    return findings

if __name__=='__main__':
    root=Path(sys.argv[1])
    result=audit(root)
    write(root/'diagnosis01'/'given_item.json',result)
    for r in result:
        print(r)
