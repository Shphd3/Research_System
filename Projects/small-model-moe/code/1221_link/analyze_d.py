"""D. Paired estimates for individual V6 models. The unit is one document."""
from pathlib import Path
import csv,sys
import numpy as np
from analyze_a import bootstrap

def main(root,folder):
    w=bootstrap(256)
    paired=bootstrap(128)
    rows=None
    with (folder/'v6_effects.csv').open('w') as f:
        a=csv.writer(f)
        a.writerow(['arm','contrast','mean','lo','hi','pair_lo','pair_hi'])
        for arm in ('full','latest'):
            df=np.load(root/f'transfer_{arm}.npz')
            if rows is None:rows=df['rows']
            assert np.array_equal(df['rows'],rows)
            labels=df['names'].tolist()
            assert df['nll'].shape==(256,len(labels),16)
            x=dict(zip(labels,df['nll'].astype(float).mean(-1).T))
            contrasts={k:v-x['native'] for k,v in x.items()}
            contrasts['skip8-restoreQ']=x['skip8']-x['restoreQ']
            for p in ('last_','four_'):
                for l,r in (('S','CS'),('direct','CS'),('shift','CS'),('wrong','CS'),('CK','CS'),('CV','CS'),('S','soft'),('coarse','CS'),('S','CK'),('S','CV'),('direct','S')):
                    contrasts[p+l+'-'+r]=x[p+l]-x[p+r]
            y=np.stack(list(contrasts.values()),axis=-1)
            stats=np.vstack([y.mean(0),np.percentile(w@y,[2.5,97.5],axis=0),
                 np.percentile(paired@y.reshape(128,2,-1).mean(1),[2.5,97.5],axis=0)])
            for i,name in enumerate(contrasts):a.writerow([arm,name,*stats[:,i]])
            print(arm,x['native'].mean(),abs(df['nll'][:,0]-df['nll'][:,1]).max())
            for i,name in enumerate(contrasts):
                print('%-17s'%name, ' '.join('%+.6f'%v for v in stats[:3,i]))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
