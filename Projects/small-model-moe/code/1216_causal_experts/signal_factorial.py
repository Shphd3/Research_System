"""A21. Diagnose bias in the history estimate without touching the current gradient."""
import itertools
import json
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F

from read_sae import restore_frozen
from utility_kernel import utility, history, shifted
from real_results import dump, previous, verify
from util import HERE, ROOT, sha, save, seal


def recent(q, g, width=16):
    x=q.unsqueeze(-1)*g.unsqueeze(-2)
    past=shifted(x.cumsum(1))
    cut=torch.zeros_like(past)
    cut[:,width:]=past[:,:-width]
    return F.normalize(((past-cut)*q.unsqueeze(-1)).sum(-2),dim=-1,eps=1.e-10)


@torch.no_grad()
def compute(m, rows, check):
    b=torch.tensor(rows,dtype=torch.long,device='cuda')
    x,y=b[:,:-1],b[:,1:]
    with torch.autocast('cuda',torch.bfloat16):
        common,_,d=m.traces(x)
    r,q,v,u,D=(d[k].float() for k in ['r','queries','values','u','D'])
    lp,gate,a=common
    U=m.study_u.float()
    beta=m.assoc_beta.float()
    after=(lp+(r*(u+beta*(q[...,None]*v).sum(-2)))@U.T).log_softmax(-1)
    post=[m.target((logp,gate,a),x,y,details=True)[1][...,:1] for logp in [lp,after]]
    delta=[U[y]-logp.exp()@U for logp in [lp,after]]
    s=torch.cat([d['strength'],torch.zeros_like(r[:,:1])],1)
    def direction(eps):return utility(q,v,r,beta,eps)
    truth=direction(post[1]*delta[1])
    signals={'legacy':direction(torch.cat([D[:,1:],torch.zeros_like(D[:,:1])],1))}
    for p,c,h in itertools.product([0,1],repeat=3):
        signals[f'p{p}g{c}s{h}']=direction(post[c]*delta[p]*(s if h else 1.))
    if check:
        torch.testing.assert_close(truth,signals['p1g1s0'])
        torch.testing.assert_close(d['gamma'][:,1:],post[0][:,:-1,0],atol=2.e-5,rtol=1.e-5)
    results={}
    for name,g in signals.items():
        action=history(q,g,'match')
        if check:
            assert not action[:,0].any()
            for t in [1,16,32,109,255]:
                z=g[:,:t].clone()
                z[:,-1].fill_(7.)
                torch.testing.assert_close(action[:,:t],history(q[:,:t],z,'match'),atol=1.e-5,rtol=1.e-5)
        for control,move in [('self',action),('donor',history(q,g,'match',True)),('roll',action.roll(1,-1)),
                             ('recent',recent(q,g))]:
            results[name+'_'+control]=(truth*move).sum(-1)
    scores=torch.stack(list(results.values()),-1)
    assert torch.isfinite(scores).all()
    return scores.cpu().numpy().astype(np.float64),list(results)

def run(i):
    docs,_,_,path,m=restore_frozen(i)
    ds=ROOT/'text'
    verify(ds)
    a18=ROOT/f'a18_{i}'
    old=verify(a18)
    dest=ROOT/f'a21_{i}'
    dest.mkdir(exist_ok=True)
    assert not (dest/'manifest.json').exists()
    files=['signal_factorial.py','utility_kernel.py','read_sae.py']
    origin=dict(a18=sha(a18/'manifest.json'),model=sha(path/'final.pt'),corpus=sha(ds/'manifest.json'),
              scripts={n:sha(HERE/n) for n in files},assets=sha(ROOT/'checks/a21_inputs.json'))
    assert origin['model']==old['provenance']['weights']
    if (dest/'origin.json').exists():assert json.load(open(dest/'origin.json'))==origin
    else:
        for name in files:shutil.copy(HERE/name,dest)
        save(dest/'origin.json',origin)
    groups=np.load(ds/'groups.npy')
    data=np.load(ds/'dev.npy')
    assert len(data)==4096 and np.array_equal(docs,data[2048:])
    err=0.
    for s in range(0,len(data),32):
        f=dest/f'part{s:04d}.npz'
        if not f.exists():
            rows=data[s:s+32]
            scores,labels=compute(m,rows,s==0)
            seen=previous(rows,m.vocab)
            tail=groups[rows[:,1:]]>=2
            masks=np.stack([np.ones_like(tail),tail&~seen,tail&seen,tail],axis=2)
            n=masks.sum(1)
            sums=np.einsum('btk,btm->bmk',scores,masks)
            with f.with_suffix('.tmp').open('wb') as fd:
                np.savez(fd,sums=sums,n=n,labels=np.asarray(labels),start=s)
            f.with_suffix('.tmp').rename(f)
        with np.load(f) as z,np.load(a18/f.name) as ref:
            assert z['start']==s and np.array_equal(z['n'],ref['n'])
            ids=z['labels'].tolist()
            order=ref['labels'].tolist()
            for key,pre in [('legacy','public'),('p1g1s0','exact')]:
                for suffix in ['self','donor','roll']:
                    q=ref['sums'][:,:,order.index(f'{pre}_match_{suffix}')]
                    new=z['sums'][:,:,ids.index(f'{key}_{suffix}')]
                    err=max(err,float(abs(new-q).max()))
                    assert err<1.e-4,err
        if s%512==0:print('A21',i,s,err,flush=True)
    seal(dest,dict(origin=origin,docs=len(data),metrics=old['metrics'],max_error=err))


if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i))

