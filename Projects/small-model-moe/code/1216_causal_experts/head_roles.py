"""Identify different prediction functions in four address heads. No training or model selection."""
from util import *
from real_results import dump
from confirm import restore
import torch,sys

def strata(data,buckets,seed=51092):
    # targets in columns 1..T, pair via flattened prediction indices (answer offset -1).
    d,width=data.shape
    t=width-1
    cache=np.full((d,len(buckets)),-1,dtype=np.int16)
    earlier=np.full((d,t),-1,dtype=np.int16)
    rows=np.arange(d)
    for pos in range(t):
        ty=data[:,pos]
        cache[rows,ty]=np.where(cache[rows,ty]==-1,pos,-2)
        earlier[:,pos]=cache[rows,data[:,pos+1]]
    r,j=np.nonzero((earlier>=1)&(buckets[data[:,1:]]>=2))
    before=earlier[r,j]
    y=data[r,j+1]
    repeat=data[r,j]==data[r,before-1]
    separation=j+1-before
    assert np.all(separation>=1) and np.all(data[r,before]==y)
    groups=(y.astype('int64')*16+np.floor(np.log2(separation)).astype(int))*16+np.floor(np.log2(j+1)).astype(int)
    rng=np.random.default_rng(seed)
    def ordered(sel):
        ids=rng.permutation(np.flatnonzero(sel))
        ids=ids[np.argsort(groups[ids],kind='stable')]
        # Rank within a stratum. Common ranks form an unambiguous pair.
        starts=np.r_[True,np.diff(groups[ids])!=0]
        positions=np.arange(len(ids))
        order=positions-np.maximum.accumulate(positions*starts)
        return groups[ids]*(len(ids0)+1)+order,ids
    ids0=np.arange(len(y))
    A,a=ordered(repeat)
    B,b=ordered(~repeat)
    _,u,v=np.intersect1d(A,B,assume_unique=True,return_indices=True)
    p,q=a[u],b[v]
    assert (groups[p]==groups[q]).all() and np.all(y[p]==y[q]) and np.all(r[p]!=r[q])
    pairs=np.stack([r[p]*t+j[p],r[q]*t+j[q]])
    assert np.unique(pairs).size==pairs.size
    return dict(pairs=pairs,previous=earlier,targets=y[p],count=[int(repeat.sum()),int((~repeat).sum())],
                types=len(np.unique(y[p])))

@torch.inference_mode()
def forward(m,data):
    assert m.parts==4
    results=[]
    for rows in np.array_split(data,np.arange(32,len(data),32)):
        block=torch.tensor(rows.astype(np.int64),device='cuda')
        x,y=block[:,:-1],block[:,1:]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            parts=m.predict(x)
            logp,_,per=m.target(parts,x,y,details=True)
            v=torch.cat([logp[...,None],parts[1],per.exp()],-1)
            results.append(v.flatten(0,1).cpu().numpy())
    return np.concatenate(results)

def read(a):
    lp=a[:,0].astype('f8')
    g=a[:,1:6].astype('f8')
    probs=a[:,6:11].astype('f8')
    s=g[:,1:].sum(1,keepdims=True)
    common=g[:,:1]*probs[:,:1]
    mix=g[:,1:]/s.clip(min=1.e-35)
    assert np.max(np.abs(common[:,0]+(g[:,1:]*probs[:,1:]).sum(-1)-np.exp(lp)))<2.e-5
    return -lp,common,mix,s*probs[:,1:]

def terms(values,paired):
    loss,c,w,h=read(values)
    brief=dict(n=len(values),actual=float(loss.mean()),
               uniform=float(-np.log((c+h.mean(-1,keepdims=True)).clip(min=1.e-35)).mean()),
               rotated=float(-np.log((c+(np.roll(w,1,-1)*h).sum(-1,keepdims=True)).clip(min=1.e-35)).mean()))
    a=paired['pairs']
    force=-np.log((c[a]+h[a]).clip(min=1.e-35))
    swapped=-np.log((c[a]+np.sum(w[a[::-1]]*h[a],-1,keepdims=True)).clip(min=1.e-35)).squeeze(-1)
    own=loss[a]
    check=-np.log((c[a]+np.sum(w[a]*h[a],-1,keepdims=True)).clip(min=1.e-35)).squeeze(-1)
    assert np.max(np.abs(check-own))<1.e-4
    return dict(conditional=w[a],forced=force,swapped=swapped,actual=own),brief

def choose(d):
    a,b=d['forced'].mean(1)
    return int((a-b).argmin()),int((a-b).argmax())

def judge(d,spec):
    h1,h2=spec
    assert h1!=h2
    A,B=d['forced']
    g1,g2=d['conditional']
    return dict(n=A.shape[0],role_a=h1,role_b=h2,
       delta_a=float((A[:,h1]-A[:,h2]).mean()),delta_b=float((B[:,h1]-B[:,h2]).mean()),
       route_a=float((g1[:,h1]-g1[:,h2]).mean()),route_b=float((g2[:,h1]-g2[:,h2]).mean()),
       gate_contrast=float(((g1[:,h1]-g1[:,h2])-(g2[:,h1]-g2[:,h2])).mean()),
       exchange_a=float((d['swapped'][0]-d['actual'][0]).mean()),
       exchange_b=float((d['swapped'][1]-d['actual'][1]).mean()),
       exchange=float((d['swapped']-d['actual']).mean()))

def run(stage):
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    home=ROOT/'remote'/stage
    cfg=json.load(open(home/'release'/(stage+'.json')))
    train=home/'results/train'
    manifest=json.load(open(train/'manifest.json'))['files']
    gold=home/'results/eval'
    texts=json.load(open(ROOT/'text/manifest.json'))['files']
    buckets=np.load(ROOT/'text/groups.npy')
    out=ROOT/(stage+'_roles');out.mkdir()
    shutil.copy(HERE/'head_roles.py',out/'head_roles.py')
    reports=[];choices={}
    for mode in ('dev','eval'):
        src=ROOT/'text'/(mode+'.npy')
        assert sha(src)==texts[src.name]
        data=np.load(src)
        sample=strata(data,buckets)
        print(mode,sample['count'],sample['pairs'].shape,sample['types'],flush=True)
        np.savez(out/(mode+'_indices.npz'),**sample)
        for arm in ['risk_all_10_gridpast','gridpast']:
            for seed in cfg['seeds']:
                name=f's{seed}_{arm}'
                path=train/name
                assert sha(path/'final.pt')==manifest[name+'/final.pt']
                m=restore(path)
                result=forward(m,data)
                if mode=='eval':ref=np.load(gold/name/'text.npz')['raw_loss']
                else:ref=np.load(path/'dev.npz')['loss']
                err=np.abs(-result[:,0]-ref.ravel())
                details,whole=terms(result,sample)
                if mode=='dev':choices[name]=choose(details)
                row=judge(details,choices[name])
                reports.append(dict(arm=arm,seed=seed,partition=mode,**row,
                        **{'full_'+k:v for k,v in whole.items()},mean_error=err.mean(),max_error=err.max(),
                        mean_nll_delta=float(np.mean(-result[:,0].astype('f8')-ref.ravel()))))
                np.savez(out/(name+'_'+mode+'.npz'),**details)
                print(mode,name,np.round([row[k] for k in ['delta_a','delta_b','gate_contrast','exchange']],4),flush=True)
        if mode=='dev':save(out/'chosen_on_dev.json',choices)
    dump(out/'roles.csv',reports)
    seal(out,dict(stage=stage,group_A='left neighbor repeated',group_B='different left neighbor',
                 source=sha(train/'manifest.json'),device=torch.cuda.get_device_name()))
if __name__=='__main__':run(sys.argv[1])

