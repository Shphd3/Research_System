"""Predict changes in answer log probability on disjoint documents. Keep abstention."""
import json
import sys
import shutil
import numpy as np
import torch

from real_results import verify
from util import ROOT,HERE,sha,save,seal
from sae_real import load_one
from sae_fit import dense_codes
from topk_sae import TopKSAE

SEEDS=(181,182)
LAMBDA=.01
METRICS=('all','new','seen','common','tail')
DIC=('mse','random','score')


def submodels():
    names={'h':['h'],'q':['q']}
    for kind in DIC:
        for seed in SEEDS:
            code=f'{kind}_{seed}'
            names[code]=[code]
            for prefix in ('h','q'):names[f'{prefix}_{code}']=[prefix,code]
    return names


def groups():
    d={k:[k] for k in ['h','q','abstain','constant','argmax','oracle']}
    for kind in DIC:
        for pref in ('','h_','q_'):
            key=pref+kind
            d[key]=[f'{key}_{s}' for s in SEEDS]
    d['roll']=['roll_'+str(s) for s in SEEDS]
    return d


def dictionaries(path):
    out={}
    for seed in SEEDS:
        for t in ('mse','score'):
            out[f'{t}_{seed}']=load_one(path/f'{t}_{seed}')
        center=torch.load(path/'bases.pt',map_location='cpu',weights_only=True)['mean']
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(231217+seed)
            net=TopKSAE(256,1024,32,center.float())
        out[f'random_{seed}']=net.eval().cuda().requires_grad_(False)
    return out


def batch(src,n):
    with np.load(src/f'part{n:04d}.npz') as z:
        assert int(z['start'])==n
        b={k:torch.from_numpy(z[k]).cuda() for k in ('q','h','value','nll','tail','fresh')}
    assert b['q'].shape==b['value'].shape==(32,256,8)
    return b


def encode(b,dics):
    # No answer- or reward-dependent transformation is allowed in this function.
    h=b['h'].float().reshape(-1,256)
    q=b['q'].float().reshape(-1,8)
    enc=dict(h=h,q=q)
    for name,d in dics.items():enc[name]=dense_codes(d,h)
    return enc


def fit_table(src,dics):
    # For a block [X,1,Y], accumulate uncentred moments in FP64.
    blocks={};dims={}
    for n in range(0,2048,32):
        b=batch(src,n)
        x=encode(b,dics)
        y=b['value'].view(-1,8)
        for k,a in x.items():dims[k]=a.shape[1]
        common=[x['h'],x['q'],torch.ones_like(y[:,:1]),y]
        for k in dics:
            r=torch.cat([*common,x[k]],1).double()
            if k not in blocks:blocks[k]=torch.zeros(r.shape[1],r.shape[1],device=y.device,dtype=r.dtype)
            blocks[k].addmm_(r.T,r)
        if n%512==0:print('moments',n,flush=True)
    return {k:a.cpu().numpy() for k,a in blocks.items()}


def solve(blocks, lam=LAMBDA):
    fits={}
    main=next(iter(blocks))
    N=blocks[main][264,264]
    assert N==524288
    ids={'h':np.arange(256),'q':np.arange(256,264)}
    for k,b in blocks.items():
        np.testing.assert_allclose(b[:273,:273],blocks[main][:273,:273],rtol=1.e-9,atol=3.e-6)
        ids[k]=np.arange(273,273+1024)
    for name,parts in submodels().items():
        B=blocks[parts[-1] if parts[-1] in blocks else main]
        idx=np.concatenate([ids[k] for k in parts])
        mu=B[264,idx]/N
        prior=B[264,265:273]/N
        var=B[np.ix_(idx,idx)]/N-np.outer(mu,mu)
        sd=np.maximum(np.diag(var),1.e-8)**.5
        cov=B[idx,265:273]/N-np.outer(mu,prior)
        # Standardized ridge transformed back to raw feature coordinates.
        coef=np.linalg.solve(var+lam*np.diag(sd**2),cov)
        bias=prior-mu@coef
        assert np.isfinite(coef).all() and np.isfinite(bias).all()
        fits[name]=(torch.from_numpy(coef).float(),torch.from_numpy(bias).float())
    return fits,torch.from_numpy(prior).float()


def choose(features,fits,constant):
    # Slot index 0 is "no change"; slots 1..8 refer to the eight fixed functions.
    def action(u):return torch.cat([torch.zeros_like(u[:,:1]),u],1).argmax(1)
    q=features['q']
    pred=dict(abstain=torch.zeros_like(q[:,0],dtype=torch.long),
              constant=action(constant.expand_as(q)),argmax=q.argmax(1)+1)
    for key,parts in submodels().items():
        x=torch.cat([features[p] for p in parts],1)
        a,b=fits[key]
        pred[key]=action(x@a+b)
    for seed in SEEDS:
        j=pred[f'mse_{seed}']
        pred['roll_'+str(seed)]=torch.where(j>0,j%8+1,j)
    return pred

def assess(src,dics,fits,default):
    coefs={k:(a.cuda(),b.cuda()) for k,(a,b) in fits.items()}
    zero=default.cuda()
    records=[]
    for start in range(2048,4096,32):
        b=batch(src,start)
        f=encode(b,dics)
        policy=choose(f,coefs,zero)
        reward=b['value'].reshape(-1,8)
        payoff=torch.cat([torch.zeros_like(reward[:,:1]),reward],1)
        policy['oracle']=payoff.argmax(1)
        keys=list(policy)
        selection=torch.stack(list(policy.values()),1)
        gains=payoff.gather(-1,selection)
        rare=b['tail'];first=b['fresh']
        mask=torch.stack([torch.ones_like(rare),rare&first,rare&~first,~rare,rare],-1)
        def total(a):
            return torch.bmm(mask.double().transpose(-1,-2),a.reshape(32,256,-1).double()).cpu().numpy()
        base=total(b['nll'])
        records.append(dict(n=mask.sum(1).cpu().numpy(),origin=base,loss=base-total(gains),
            coverage=total(selection!=0),positive=total(gains>0),
            best=total(gains>=payoff.max(1,keepdim=True).values-1.e-7),
            index=selection.reshape(32,256,-1).byte().cpu().numpy()))
        if start%512==0:print('policy',start,flush=True)
    return dict(labels=np.asarray(keys),**{k:np.concatenate([r[k] for r in records]) for k in records[0]})


@torch.no_grad()
def run(i):
    torch.backends.cuda.matmul.allow_tf32=False
    src=ROOT/f'a23_{i}'
    info=verify(src)
    data=ROOT/f'a17_fit_{i}'
    verify(data)
    assert sha(data/'manifest.json')==info['origin']['dictionaries']
    d=ROOT/f'a23_action_{i}'
    d.mkdir(exist_ok=True)
    assert not (d/'manifest.json').exists()
    files=['value_ridge.py','topk_sae.py','sae_fit.py','sae_real.py']
    origin=dict(labels=sha(src/'manifest.json'),scripts={k:sha(HERE/k) for k in files},
             dictionaries=sha(data/'manifest.json'),lambda_ridge=LAMBDA)
    if (d/'origin.json').exists():assert json.load(open(d/'origin.json'))==origin
    else:
        for k in files:shutil.copy(HERE/k,d)
        save(d/'origin.json',origin)
    nets=dictionaries(data)
    if not (d/'model.pt').exists():
        blocks=fit_table(src,nets)
        fits,default=solve(blocks)
        torch.save(dict(models=fits,default=default),d/'model.partial')
        (d/'model.partial').rename(d/'model.pt')
    else:
        old=torch.load(d/'model.pt',map_location='cpu',weights_only=True)
        fits,default=old['models'],old['default']
    output=assess(src,nets,fits,default)
    assert output['n'][:,1].sum()==84208 and output['n'][:,2].sum()==20589
    assert np.isfinite(output['loss']).all()
    assert set(output['labels'])==set(sum(groups().values(),[]))
    np.savez(d/'scores.npz',**output)
    seal(d,dict(origin=origin,training=2048,dev=2048,metrics=METRICS,groups=groups()))


if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i))

