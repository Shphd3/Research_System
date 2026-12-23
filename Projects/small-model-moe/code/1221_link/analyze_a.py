from pathlib import Path
import sys,csv
import numpy as np
def bootstrap(n,seed=122121):
    ix=np.random.default_rng(seed).integers(n,size=(10000,n))
    counts=np.zeros((10000,n))
    np.add.at(counts,(np.arange(10000)[:,None],ix),1)
    return counts/n
def table(x,names,dest):
    # Nseed, Ndoc, Ntask, Nmetric
    mu=x.mean(0); y=mu.mean(1)
    mean=y.mean(0); tasks=mu.mean(0)
    seed=x.mean((1,2))
    w=bootstrap(len(y))
    wb=bootstrap(len(y)//2)
    lo,hi=np.percentile(w@y,[2.5,97.5],axis=0)
    pl,ph=np.percentile(wb@y.reshape(len(y)//2,2,-1).mean(1),[2.5,97.5],axis=0)
    with dest.open('w') as f:
        a=csv.writer(f);a.writerow(['contrast','mean','lo','hi','pair_lo','pair_hi','continuation','summary','1213','1214','1215'])
        for j,k in enumerate(names):
            a.writerow([k,mean[j],lo[j],hi[j],pl[j],ph[j],*tasks[:,j],*seed[:,j]])
    return mean,lo,hi
def main(root,folder,tag):
    files=[np.load(root/f'{tag}{s}.npz') for s in [1213,1214,1215]]
    names=files[0]['names'].tolist()
    assert all(np.array_equal(f['ids'],files[0]['ids']) and f['names'].tolist()==names for f in files)
    x=np.stack([f['nll'] for f in files]).astype(float).mean(-1).transpose(0,1,3,2)
    data=dict(zip(names,np.moveaxis(x,-1,0)))
    arr={}
    for k,v in data.items():
        r=k.split('_')[0]
        arr[k]=v-data[r+'_native']
        if k.endswith('_CS'):
            for other in ['wrong','S','shift','CK','CV','RC']:
                ctrl=k[:-2]+other
                if ctrl in data:arr[ctrl+'-CS']=data[ctrl]-v
            arr[k+'-gain']=data[r+'_coarse']-v
        if k.endswith('_soft') or k.endswith('_top'):
            for other in ['S','mis','other_z','rand','own','miss','selftop','recent','joint']:
                ctrl=k.rsplit('_',1)[0]+'_'+other
                if ctrl in data:arr[ctrl+'-'+k.split('_')[-1]]=data[ctrl]-v
        if k.endswith('_rawSoft'):arr[k+'-rawS']=v-data[k[:-7]+'rawS']
    m,lo,hi=table(np.stack(list(arr.values()),axis=-1),list(arr),folder/f'{tag}_effects.csv')
    for r in range(2,7):
        c=f'R{r}_coarse'
        if c not in arr:continue
        j=list(arr).index(c)
        num=arr[c].mean()
        print(c,'%.6f [%.6f,%.6f]'%(num,lo[j],hi[j]))
        if lo[j]>0 and num>0.001:
            print('Recovery', {n:round(v.mean()/num,4) for n,v in arr.items() if n.startswith(c[:3]) and n.endswith('_CS-gain')})
    print('native',data['R6_native'].mean((0,1)))
    print('top',np.bincount(np.stack([f['wins'] for f in files]).ravel())/np.stack([f['wins'] for f in files]).size)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
