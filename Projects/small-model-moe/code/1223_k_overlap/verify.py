from geometry import *
import pandas as pd
from hashlib import sha256
S=O.parent/'1222_stage_write'
sets=[]
for tag in ['m32','m24','main','hold']:
    ids=np.load(S/f'{tag}.npz')['ids']
    rows=set(tuple(r) for r in ids[:,:20])
    sets.append(rows)
    print(tag,len(ids),len(rows),'distinct first 20')
print('shared first 20 between question panels',len(sets[0]&sets[1]),'between web panels',len(sets[2]&sets[3]))
a=pd.read_csv(O/'geometry_draws.csv')
for tag in ['m32','m24']:
    nn=32 if tag=='m32' else 16
    for mode,ix in assignments(nn,20,1223090):
        if mode not in ['subject','mixed']:continue
        P=[]
        for t in [1,2]:
            x=np.load(O/f'{tag}_K{t}.npy').transpose(0,2,1,3).reshape(-1,4,128)[ix].transpose(0,2,1,3)
            v=np.linalg.svd(x.astype('f8'),full_matrices=False)[2][...,:8,:]
            P.append(v.swapaxes(-1,-2)@v)
        check=(P[0]*P[1]).sum((-1,-2)).mean()/8
        row=a[(a.panel==tag)&(a.kind=='K')&(a['T']==20)&(a.draw==0)&(a.grouping==mode)&(a.metric=='overlap_raw')&(a.early==1)&(a.late==2)]
        print('SVD check',tag,mode,check,check-row.value.item(),flush=True)
        assert abs(check-row.value.item())<1e-8
    for t in (1,2,4,7):
        z=np.load(O/'maps.npz')
        mat=np.concatenate([z[f'hi{t}'],z[f'lo{t}']],2)
        assert np.allclose(mat.swapaxes(1,2)@mat,np.eye(8),atol=1e-8)
d=pd.read_csv(O/'reads.csv')
records=[];docs=[];contrast=[]
for panel in ['main','hold']:
    for mode in ['q','tv']:
        data=dict(np.load(O/f'{panel}_{mode}.npz'))
        n,T=data['ref'].shape
        boot=np.random.default_rng(122311).integers(0,n,size=(5000,n))
        deltas={}
        for t in range(1,10):
            x,y=[data[f'{t}_{key}_delta'].astype(float).mean(1) for key in ('hi','lo')]
            tv1,tv2=[data[f'{t}_{key}_tv'].astype(float) for key in ('hi','lo')]
            delta=x-y
            deltas[t]=delta
            if mode=='q':
                r=d[(d.panel==panel)&(d.layer==t)&(d.pair=='hi-lo')&(d.metric=='delta')&(d.group=='all')].iloc[0]
                assert abs(delta.mean()-r.difference)<1e-9
                continue
            assert abs(tv1-tv2).max()<3e-5
            l,h=np.quantile(delta[boot].mean(1),[.025,.975])
            records.append(dict(panel=panel,layer=t,n=n,tv_hi=tv1.mean(),tv_lo=tv2.mean(),delta_hi=x.mean(),delta_lo=y.mean(),difference=delta.mean(),lo=l,hi=h))
            for i in range(n):docs.append(dict(panel=panel,doc=i,layer=t,first=x[i],second=y[i],difference=delta[i]))
        for j,k in [(2,3),(4,5),(4,6),(5,6),(7,8),(7,9),(8,9)]:
            diff=deltas[j]-deltas[k]
            l,h=np.quantile(diff[boot].mean(1),[.025,.975])
            contrast.append(dict(panel=panel,matched='K' if mode=='q' else 'TV',first=j,second=k,difference=diff.mean(),lo=l,hi=h))
save('matched_tv',records);save('tv_doc_delta',docs);save('reader_contrasts',contrast)
print('validated raw replay deltas, reader contrasts and TV')
