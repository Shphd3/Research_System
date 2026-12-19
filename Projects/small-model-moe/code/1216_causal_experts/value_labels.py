"""A23. Label fixed convex shifts toward each slot using log probability of revealed answers."""
import json
import sys
import shutil

import numpy as np
import torch
from read_sae import restore_frozen
from real_results import previous, verify
from util import HERE, ROOT, seal, save, sha

SCALE=.1


@torch.no_grad()
def observations(m, rows, buckets, check):
    b=torch.tensor(rows,dtype=torch.long,device='cuda')
    x,y=b[:,:-1],b[:,1:]
    obs=[]
    def take_input(module,values,_):obs.append(values[0].float())
    hook=m.assoc_qnet.register_forward_hook(take_input)
    try:
        with torch.autocast('cuda',torch.bfloat16):common,orig,d=m.traces(x)
    finally:hook.remove()
    assert len(obs)==1
    h=obs[0]
    q,v,u,r=(d[k].float() for k in ['queries','values','u','r'])
    lp,gate,address=common
    U=m.study_u.float()
    def predict(q):
        z=lp+m.revise(u,r,q,v)@U.T
        return (z.log_softmax(-1),gate,address)
    base=predict(q)
    before=m.target(base,x,y)
    ptr=(address*(x[:,None,None,:]==y[:,None,:,None])).sum(-1).transpose(1,2)
    copy=(ptr*gate[...,1:]).sum(-1).log()
    vocab=gate[...,0].log()
    def logprob(pred):
        p=pred[0].gather(-1,y[...,None]).squeeze(-1)
        return torch.logaddexp(p+vocab,copy)
    torch.testing.assert_close(before,logprob(base),atol=4.e-6,rtol=2.e-6)
    scores=[]
    for j in range(q.size(-1)):
        after=q*(1.-SCALE)
        after[...,j]+=SCALE
        pred=predict(after)
        reward=logprob(pred)-before
        if check:
            torch.testing.assert_close(after.sum(-1),torch.ones_like(before),atol=5.e-7,rtol=0.)
            torch.testing.assert_close(reward,m.target(pred,x,y)-before,atol=6.e-6,rtol=1.e-5)
        scores.append(reward)
    reward=torch.stack(scores,-1)
    if check:
        # a choice among the alternatives recomputed in a single pass
        idx=torch.arange(x.numel(),device=x.device).view_as(x)%8
        local=q*(1-SCALE)+SCALE*torch.nn.functional.one_hot(idx,num_classes=q.size(-1))
        realized=m.target(predict(local),x,y)-before
        torch.testing.assert_close(realized,reward.gather(-1,idx[...,None])[...,0],atol=6.e-6,rtol=1.e-5)
        for t in [1,11,64,171,255]:
            other=x.clone()
            other[:,t:]=(x[:,t:]+225)%m.vocab
            with torch.autocast('cuda',torch.bfloat16):
                alt=m.encode(other)
                torch.testing.assert_close(alt[:,:t],h[:,:t],atol=0.,rtol=0.)
                torch.testing.assert_close(m.assoc_qnet(alt).float().softmax(-1)[:,:t],
                                           q[:,:t],atol=0.,rtol=0.)
    assert torch.isfinite(reward).all()
    # BF16 traces need only 16 bits per state if representable in FP16.
    stored=h.half() if h.half().float().equal(h) else h
    tail=buckets[rows[:,1:]]>=2
    fresh=~previous(rows,m.vocab)
    assert torch.isneginf(copy[torch.as_tensor(fresh,device=x.device)]).all()
    return dict(h=stored.cpu().numpy(),q=q.cpu().numpy(),value=reward.cpu().numpy(),
                nll=-before.cpu().numpy(),tail=tail,fresh=fresh)


def run(i):
    docs,_,_,path,m=restore_frozen(i)
    ds=ROOT/'text'
    verify(ds)
    d=ROOT/f'a23_{i}'
    d.mkdir(exist_ok=True)
    assert not (d/'manifest.json').exists()
    a=ROOT/f'a17_fit_{i}'
    verify(a)
    files=['value_labels.py','read_sae.py','associative.py','expert.py','study.py']
    origin=dict(model=sha(path/'final.pt'),source=str(path),text=sha(ds/'manifest.json'),
        dictionaries=sha(a/'manifest.json'),check=sha(ROOT/'checks/a23_inputs.json'),
        programs={p:sha(HERE/p) for p in files})
    assert origin['model']==json.load(open(a/'origin.json'))['lm']
    if (d/'origin.json').exists():assert json.load(open(d/'origin.json'))==origin
    else:
        for p in files:shutil.copy(HERE/p,d)
        save(d/'origin.json',origin)
    groups=np.load(ds/'groups.npy')
    rows=np.load(ds/'dev.npy')
    assert len(rows)==4096 and np.array_equal(rows[2048:],docs)
    for s in range(0,4096,32):
        f=d/f'part{s:04d}.npz'
        if f.exists():continue
        result=observations(m,rows[s:s+32],groups,s==0)
        with f.with_suffix('.partial').open('wb') as fd:
            np.savez(fd,**result,start=s)
        f.with_suffix('.partial').rename(f)
        if s%512==0:print('A23',i,s,flush=True)
    seal(d,dict(origin=origin,step=SCALE,prefixes=[1,11,64,171,255],count=len(rows),actions=8))


if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i))
