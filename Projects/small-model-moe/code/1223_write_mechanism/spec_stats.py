from stats import write,L,O,boot,ci
import itertools,json,numpy as np,hashlib
def analyze():
    f=O.parent/'1220_pair/d384/input/tok_bucket.npy'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.load(open(f.parent.parent/'run_base/config.json'))['data_sha256'][f.name]
    res=dict(np.load(O/'contrast.npz'));b=np.load(f)[res['y']];raw=res['ref'].astype(float)
    assert raw.shape==(512,32) and np.array_equal(np.load(O/'spec.npz')['ids'][:,-32:],res['y'])
    assert res['err'].max()<3e-5
    n=len(raw);bs=boot(n)
    low=b>=3;head=b==0;bins=np.minimum(10,np.floor(raw).astype(int))
    cnt=[];ok=[]
    for j in range(11):
        l,h=[int(((bins==j)&r).sum()) for r in (low,head)]
        if min(l,h)>=20:ok.append(j)
        cnt.append(dict(bin=j,low=l,head=h,eligible=min(l,h)>=20,common_weight=min(l,h) if j in ok else 0))
    write('spec_bins.csv',cnt)
    assert ok
    out=[];cases=[]
    def compute(groups,delta):
        mask=np.stack([(g&v) for g in groups for v in [low,head]],axis=-1)
        counts=mask.sum(1);den=np.vstack([counts.sum(0),bs@counts]).reshape(5001,-1,2)
        valid=np.min(den,axis=(1,2))>0
        weights=den[valid].min(-1,keepdims=True).astype(float);weights/=weights.sum(1,keepdims=True)
        def means(x):
            num=(mask*x[:,:,None]).sum(1)
            return ((np.vstack([num.sum(0),bs@num]).reshape(5001,-1,2)[valid]/den[valid])*weights).sum(1)
        return den[0].sum(0),means(delta),means(raw),mask.any(2).sum(1).astype(bool).sum()
    for i,p in enumerate([c for c in itertools.combinations(range(8),4) if 0 in c]):
        delta=res[f'd{i}_0'].astype(float)-res[f'd{i}_1']
        for mode,g in [('raw',[np.ones_like(b,dtype=bool)]),('matched',[bins==j for j in ok])]:
            counts,est,diff,ndoc=compute(g,delta)
            l,h=est.T
            for group,signal in [('low',l),('head',h),('difference',l-h)]:
                out.append(dict(split=''.join(str(j+1) for j in p),mode=mode,group=group,docs=int(ndoc),low=int(counts[0]),head=int(counts[1]),lowNLL=diff[0,0],headNLL=diff[0,1],mean=signal[0],**ci(signal[1:]),replicates=len(signal)-1,tv=res[f'tv{i}'].mean()))
            if mode=='matched':cases.append(abs((l-h)[0]))
    write('spec_estimates.csv',out)
    print('check TV',res['err'].max(),'counts',cnt,'rank',1+sum(s>cases[0] for s in cases),len(cases))
    for row in out[:6]:print(row)
if __name__=='__main__':analyze()
