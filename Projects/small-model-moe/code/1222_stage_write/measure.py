import os,sys,csv
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
O=Path(os.environ['SW_OUT']);L=Path(os.environ['SW_LOG'])
def write(name,rows):
    with open(L/(name+'.csv'),'w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def boots(n):
    ids=np.random.default_rng(122219).integers(n,size=(5000,n))
    return np.asarray([np.bincount(ii,minlength=n) for ii in ids])/n
def ci(x,b):
    v=x.mean()
    l,h=np.quantile(b@x,[.025,.975])
    return v,l,h
def single(t):return 'one%d_%d_K'%(t,t) if t in (2,4,7) else f'new{t}_K'
def tab(panel,show=False):
    raw=dict(np.load(O/(panel+'_raw.npz')));n,q=raw['y'].shape
    expected={'main':(384,128,32),'hold':(256,128,32),'long':(128,512,32),'m32':(512,32,8),'m24':(256,24,8),'pilot':(8,128,32)}
    N,T,Q=expected[panel]
    ids=np.load(O/(panel+'.npz'))['ids']
    assert (n,q)==(N,Q) and ids.shape==(N,T+(Q==32)) and np.array_equal(ids[:,-q:],raw['y'])
    assert np.array_equal(raw['n_drop7_KF'],raw['n_seg7_KF'])
    assert all(np.isfinite(x).all() for x in raw.values())
    meta=dict(panel=panel,docs=n,targets=n*q);b=boots(n)
    avg=lambda x:x.mean(1,dtype=float)
    base=avg(raw['ref'])
    effect=[];geometry=[];paths=[];records=[];comparisons=[];profiles=[]
    z={k[2:]:avg(x)-base for k,x in raw.items() if k.startswith('n_')}
    def add(name,v):
        e,l,h=ci(v,b);comparisons.append(dict(**meta,contrast=name,delta=e,lo=l,hi=h,positive=sum(v>0)))
    for name,v in z.items():
        e,l,h=ci(v,b)
        k=avg(raw['kl_'+name]);flips=(raw['top_'+name]!=raw['top']).mean()
        effect.append(dict(**meta,arm=name,base=base.mean(),delta=e,lo=l,hi=h,positive=sum(v>0),kl=k.mean(),flips=flips))
        if show and name.startswith(('seg','drop','rewrite','new','one')):print(name,*np.round([e,l,h,k.mean()],5))
    for t in (2,4,7):
        add(f'drop-seg{t}',z[f'drop{t}_KF']-z[f'seg{t}_KF'])
        add(f'seg-rewrite{t}',z[f'seg{t}_KF']-z[f'rewrite{t}_KF'])
        if panel!='long':
            add(f'segK-F{t}',z[f'seg{t}_K']-z[f'seg{t}_F'])
            add(f'seg-first{t}',z[f'seg{t}_KF']-z[f'one{t}_{t}_KF'])
    for a in ['seg','rewrite','drop']:
        add(a+'4-7',z[a+'4_KF']-z[a+'7_KF'])
    if panel!='long':
        add('lastB-lastC',z['one4_6_KF']-z['one7_9_KF'])
        for t in (2,4,7):
            add(f'segKF-F{t}',z[f'seg{t}_KF']-z[f'seg{t}_F'])
        for i,j in [(5,6),(8,9)]:
            for c in ['K','F','KF']:add(f'new{j}-new{i}_{c}',z[f'new{j}_{c}']-z[f'new{i}_{c}'])
    if panel=='long':return effect,comparisons,geometry,paths,records,profiles
    geo={k:avg(v) for k,v in np.load(O/(panel+'_geo.npz')).items()}
    for key,v in geo.items():
        e,l,h=ci(v,b)
        geometry.append(dict(**meta,comparison=key,mean=e,lo=l,hi=h))
    for i in [2,5,8]:
        for typ in 'KVF':
            add(f'adj{typ}{i+1}-{i}',geo[f'adj{typ}{i+1}']-geo[f'adj{typ}{i}'])
    for t in range(2,10):
        u=single(t);key=geo[f'anchorK{t}']
        k=avg(raw['kl_'+u]);cols={v:raw[f'{v}_{t}'].astype(float) for v in ['score','tv','readK','readF','outK','outF']}
        lo=np.argsort(key)[:n//4];bs=boots(len(lo))
        a=avg(raw[f'kl_late{t}_K']);w=avg(raw[f'kl_shift{t}_K']);nat=avg(raw[f'kl_nativeShift{t}_K'])
        diff,lower,upper=ci((w-a)[lo],bs)
        ll,l0,l1=ci((z[f'shift{t}_K']-z[f'late{t}_K'])[lo],bs)
        paths.append(dict(**meta,layer=t,k_overlap=key.mean(),f_overlap=geo[f'anchorF{t}'].mean(),**{name:arr.mean() for name,arr in cols.items()},kl=k.mean(),rho_overlap_nll=spearmanr(key,z[u]).statistic,rho_overlap_kl=spearmanr(key,k).statistic,rho_tv_kl=spearmanr(cols['tv'],k).statistic,rho_out_kl=spearmanr(cols['outK'],k).statistic))
        profiles.append(dict(panel=panel,layer=t,n_low=len(lo),low_K=key[lo].mean(),kl_late=a[lo].mean(),kl_wrong=w[lo].mean(),kl_delta=diff,kl_lo=lower,kl_hi=upper,nll_delta=ll,nll_lo=l0,nll_hi=l1,kl_native_shift=nat[lo].mean(),low_KL_count=int((a[lo]<=.001).sum())))
        for idx in range(n):
            records.append(dict(panel=panel,slot=idx,layer=t,overlap=key[idx],f_overlap=geo[f'anchorF{t}'][idx],**{name:arr[idx] for name,arr in cols.items()},kl=k[idx],delta=z[u][idx],late=a[idx],wrong=w[idx],native_wrong=nat[idx]))
    return effect,comparisons,geometry,paths,records,profiles
if __name__=='__main__':
    if len(sys.argv)>1:tab(sys.argv[1],True)
    else:
        result=[tab(s) for s in ['main','hold','long','m32','m24']]
        for name,c in zip(['effects','comparisons','overlap','path','per_doc','counter'],zip(*result)):write(name,sum(c,[]))
