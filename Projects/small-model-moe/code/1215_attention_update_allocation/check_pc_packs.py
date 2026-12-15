"""Provenance sensitivity only. Reduce the already archived P2 arrays by previous P1 intervention."""
from read_pc import ROOT,boot
import numpy as np
import pandas as pd
def check():
    p=np.load(ROOT/'inputs/pc2_probe.npz')
    earlier=set();train=set()
    for i in range(4):
        e=np.load(ROOT/f'pc-r1/effects{i}.npz')
        for j,part in enumerate(('fresh','replicate')):
            b=np.load(ROOT/f'pc-r1/{part}{i}.npz')
            if not j:train.update(b['doc'].flatten())
            earlier.update(b['doc'][np.isin(b['idx'],e['idx'][e['split']==j])].flatten())
    sets=[np.load(ROOT/f'pcverify-r3/swap{i}.npz')for i in range(4)]
    ids=np.concatenate([s['idx']for s in sets])
    docs=p['doc'][ids]
    assert len(earlier)==1280 and len(train)==16384 and not set(docs.flatten())&train
    reused=np.isin(docs,list(earlier))
    assert np.all(reused.all(1)==reused.any(1)) and reused.sum()==256
    mask=reused.all(1)
    x=p['ids'][ids,:,:-1]
    z=np.concatenate([s['z']for s in sets])[:,:,:63,1]
    y=np.concatenate([s['data']for s in sets])[:,:,:,:,0]
    ok=p['flags'][x,2]&(p['counts'][x]>=16)&(np.abs(z)>=2)
    drop=y[:,:,:,10]-y[:,:,:,0]
    rand=y[:,:,:,13:17].mean(-1)-y[:,:,:,0]
    cond=y[:,:,:,11]-y[:,:,:,0]
    rows=[]
    for name,sel in [('all',np.ones(len(ids),bool)),('P1_also',mask),('P2_only',~mask)]:
        n=int(sel.sum())
        row=dict(packs=n,docs=4*n,panel=name,positions=int(ok[sel].sum()))
        for k,d in [('drop',drop),('random',rand),('net',drop-rand),('conditional',cond)]:
            row[k],row[k+'_lo'],row[k+'_hi']=boot(d[sel].reshape(n,-1),ok[sel].reshape(n,-1))
        rows.append(row)
    df=pd.DataFrame(rows)
    first=pd.read_csv(ROOT/'real_results/pc_verify.csv').query("pc==2 & group=='strong_ws_enough'").iloc[0]
    for k in ('net','net_lo','net_hi','drop','conditional','random'):
        assert abs(df.iloc[0][k]-first[k])<1.e-7
    df.to_csv(ROOT/'reviews/pc2_packs.csv',index=False,encoding='utf-8-sig')
    print(df[['packs','docs','panel','positions','drop','random','net','net_lo','net_hi','conditional']].round(6).to_string(index=False))
if __name__=='__main__':check()
