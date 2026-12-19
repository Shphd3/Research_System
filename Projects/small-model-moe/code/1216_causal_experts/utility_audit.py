"""A18. Does yesterday's optimal reading direction predict the next change?"""
import json
import shutil
import sys
import numpy as np
import torch
from torch.nn import functional as F
from read_sae import restore_frozen
from utility_kernel import utility, recordings, history
from real_results import dump, previous, verify
from util import HERE, ROOT, sha, save, seal


def validate_logits(m,x,y,gate,v,r,q,u,common,truth,actual):
    """Autograd with the pointer marginalized, no use of the full training objective."""
    with torch.enable_grad():
        rows=slice(0,3)
        ix=slice(0,111)
        def sub(x):return x[rows,ix].double()
        lp,g,a=common
        current=x[rows,:111]
        next_id=y[rows,:111]
        w=sub(q).log().requires_grad_(True)
        p=w.softmax(-1)
        part=sub(r)*(sub(u)+m.assoc_beta.double()*(p[...,None]*sub(v)).sum(-2))
        scores=sub(lp)+part@m.study_u.T.double()
        parts=scores.log_softmax(-1),sub(g),a[rows,:,:111,:111].double()
        val=m.target(parts,current,next_id)
        ref,=torch.autograd.grad(val.sum(),w)
        torch.testing.assert_close(ref,sub(truth),rtol=.0003,atol=3.e-6)
        torch.testing.assert_close(val,sub(actual),rtol=5.e-6,atol=1.e-5)
    return float((ref-sub(truth)).abs().max())


@torch.no_grad()
def compute(m,batch,check=False):
    x,y=batch[:,:-1],batch[:,1:]
    with torch.autocast('cuda',torch.bfloat16):
        common,full,d=m.traces(x)
    r,q,v,u,D=(d[k].float() for k in ['r','queries','values','u','D'])
    lp,gate,a=common
    beta=m.assoc_beta.float()
    U=m.study_u.float()
    logits=lp+(r*(u+beta*(q[...,None]*v).sum(-2)))@U.T
    after=(logits.log_softmax(-1),gate,a)
    actual,post,_=m.target(after,x,y,details=True)
    error=post[...,:1]*(U[y]-(after[0].exp()@U))
    g=utility(q,v,r,beta,error)
    approx=utility(q,v,r,beta,torch.cat([D[:,1:],torch.zeros_like(D[:,:1])],1))
    stats=recordings(q,g,approx)
    test={}
    if check:
        test['autograd_max']=validate_logits(m,x,y,gate,v,r,q,u,common,g,actual)
        test['orig_mae']=float((actual-m.target(full,x,y)).abs().mean())
        # The statistics of actions strictly through t depend on x[0..t].
        for t in (1,11,63,125,255):
            for signal in (approx,g):
                for pool in ('mean','match'):
                    for swap in (False,True):
                        full_dir=history(q,signal,pool,swap)[:,:t]
                        short=signal[:,:t].clone()
                        short[:,-1]=999.
                        clipped=history(q[:,:t],short,pool,swap)
                        torch.testing.assert_close(full_dir,clipped,atol=5.e-6,rtol=5.e-5)
        test['prefixes']=5
    vals=torch.stack(list(stats.values())+[actual,g.norm(dim=-1),approx.norm(dim=-1)],-1)
    assert torch.isfinite(vals).all()
    return vals.cpu().numpy(),list(stats)+['logprob','norm','approx_norm'],test


def run(index):
    docs,_,_,path,m=restore_frozen(index)
    dest=ROOT/f'a18_{index}'
    dest.mkdir(exist_ok=True)
    assert not (dest/'manifest.json').exists()
    ds=ROOT/'text'
    verify(ds)
    src=('utility_audit.py','utility_kernel.py','test_utility_kernel.py','read_sae.py')
    origin=dict(weights=sha(path/'final.pt'),training=str(path),corpus=sha(ds/'manifest.json'),
       scripts={p:sha(HERE/p) for p in src},assets=sha(ROOT/'checks/a18_inputs.json'))
    if (dest/'origin.json').exists():assert json.load(open(dest/'origin.json'))==origin
    else:
        for f in src:shutil.copy(HERE/f,dest)
        save(dest/'origin.json',origin)
    groups=np.load(ds/'groups.npy')
    data=np.load(ds/'dev.npy')
    assert len(data)==4096 and np.array_equal(data[2048:],docs)
    for s in range(0,len(data),32):
        f=dest/f'part{s:04d}.npz'
        if f.exists():continue
        rows=data[s:s+32]
        scores,labels,checks=compute(m,torch.tensor(rows,dtype=torch.long,device='cuda'),s==0)
        seen=previous(rows,m.vocab)
        tail=groups[rows[:,1:]]>=2
        masks=np.stack([np.ones_like(tail),tail&~seen,tail&seen,tail],axis=2)
        n=masks.sum(axis=1)
        sums=np.einsum('btk,btm->bmk',scores.astype('float64'),masks)
        if s==0:
            assert checks['autograd_max']<1.e-5 and checks['prefixes']==5
            print(checks,flush=True)
            save(dest/'checks.json',checks)
        with f.with_suffix('.partial').open('wb') as fd:
            np.savez(fd,sums=sums,n=n,labels=np.asarray(labels),start=s)
        f.with_suffix('.partial').rename(f)
        if s%512==0:print('A18',index,s,flush=True)
    seal(dest,dict(provenance=origin,docs=len(data),length=256,metrics=['all','new','seen','tail']))


if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i))

