"""A19. Frozen language model, single-step read update after each revealed token."""
import csv
import json
import shutil
import sys
import numpy as np
import torch
from read_sae import restore_frozen
from utility_kernel import utility, history
from real_results import dump, previous, verify
from util import HERE, ROOT, sha, save, seal

METRICS=('all','new','seen','tail','common','choice')


@torch.no_grad()
def compute(m,rows,tail,check):
    batch=torch.as_tensor(rows.astype('int64'),device=m.study_u.device)
    x,y=batch[:,:-1],batch[:,1:]
    with torch.autocast('cuda',torch.bfloat16):
        common,full,d=m.traces(x)
    r,q,v,u,D=(d[k].float() for k in ['r','queries','values','u','D'])
    lp,gate,a=common
    beta=m.assoc_beta.float()
    U=m.study_u.float()
    def lp_for(weights):
        l=r*(u+beta*(weights[...,None]*v).sum(-2))
        return (lp+l@U.T).log_softmax(-1)
    base=lp_for(q)
    orig,post,_=m.target((base,gate,a),x,y,details=True)
    error=post[...,:1]*(U[y]-base.exp()@U)
    exact=utility(q,v,r,beta,error)
    approx=utility(q,v,r,beta,torch.cat([D[:,1:],torch.zeros_like(D[:,:1])],1))
    proposal=history(q,exact,'match')
    rolled=proposal.roll(1,-1)
    cross=history(q,exact,'match',True)
    constant=history(q,exact,'mean')
    public=history(q,approx,'match')
    adjustments={'base':None,'plus':.1*proposal,'minus':-.1*proposal,'roll':.1*rolled,
                 'donor':.1*cross,'mean':.1*constant,'public':.1*public,'negative_public':-.1*public}
    for size in [.025,.05,.2,.4,.8]:adjustments['step'+str(size)]=proposal*size
    # Exact vocabulary set absent from x[0..t]. Never use y to allocate scores.
    used=torch.zeros_like(base,dtype=torch.uint8).scatter_(-1,x[...,None],1).cummax(1).values.bool()
    fresh=~used.gather(-1,y[...,None]).squeeze(-1)
    assert np.array_equal(fresh.cpu().numpy(),~previous(rows,m.vocab))
    rare=torch.tensor(tail,dtype=torch.bool,device=x.device)
    masks=torch.stack([torch.ones_like(rare),rare&fresh,rare&~fresh,rare,~rare],-1)
    # Group 5 uses the same denominator as the low-frequency first occurrences.
    n=masks.sum(1)
    n=torch.cat([n,n[:,1:2]],-1)
    pmi=(a*(y[:,None,:,None]==x[:,None,None,:])).sum(-1).transpose(1,2)
    ptr=(pmi*gate[...,1:]).sum(-1).log()
    scale=gate[...,0].log()
    if check:assert torch.isneginf(ptr[fresh]).all()
    samples=[]
    for name,move in adjustments.items():
        if move is None:
            after=base
        else:
            probs=torch.softmax(q.log()+move,-1)
            if check:
                assert torch.equal(move[:,0],torch.zeros_like(move[:,0]))
                assert torch.isfinite(probs).all()
            after=lp_for(probs)
        word=after.gather(-1,y[...,None]).squeeze(-1)
        loss=-torch.logaddexp(word+scale,ptr)
        if check:
            torch.testing.assert_close(loss,-m.target((after,gate,a),x,y),atol=1.e-5,rtol=1.e-5)
            if move is None:torch.testing.assert_close(loss,-orig,atol=1.e-5,rtol=1.e-5)
        # Only selected positions need a full unseen candidate normalization.
        choose=rare&fresh
        at=after[choose].masked_fill(used[choose],-torch.inf)
        choice=torch.zeros_like(word)
        choice[choose]=at.logsumexp(-1)-word[choose]
        loss_sum=(loss[...,None]*masks).sum(1,dtype=torch.float64)
        choice_sum=choice.sum(1,keepdim=True,dtype=torch.float64)
        samples.append(torch.cat([loss_sum,choice_sum],1))
    tally=torch.stack(samples,1)
    slope=((exact*proposal).sum(-1)[...,None]*masks).sum(1,dtype=torch.float64)
    assert torch.isfinite(tally).all()
    return tally.cpu().numpy(),n.cpu().numpy(),slope.cpu().numpy(),list(adjustments)


def run(index):
    docs,_,_,path,m=restore_frozen(index)
    ds=ROOT/'text'
    verify(ds)
    a18=ROOT/f'a18_{index}'
    old=verify(a18)
    dest=ROOT/f'a19_{index}'
    dest.mkdir(exist_ok=True)
    assert not (dest/'manifest.json').exists()
    files=['finite_read.py','utility_kernel.py','read_sae.py']
    origin=dict(a18=sha(a18/'manifest.json'),model=sha(path/'final.pt'),corpus=sha(ds/'manifest.json'),
                scripts={n:sha(HERE/n) for n in files},assets=sha(ROOT/'checks/a19_inputs.json'))
    assert origin['model']==old['provenance']['weights']
    if (dest/'origin.json').exists():assert json.load(open(dest/'origin.json'))==origin
    else:
        for name in files:shutil.copy(HERE/name,dest)
        save(dest/'origin.json',origin)
    groups=np.load(ds/'groups.npy')
    data=np.load(ds/'dev.npy')
    errors=[]
    for s in range(0,4096,32):
        f=dest/f'part{s:04d}.npz'
        if not f.exists():
            rows=data[s:s+32]
            loss,n,slope,labels=compute(m,rows,groups[rows[:,1:]]>=2,s==0)
            with f.with_suffix('.tmp').open('wb') as fd:
                np.savez(fd,sums=loss,n=n,slope=slope,labels=np.asarray(labels),start=s)
            f.with_suffix('.tmp').rename(f)
        with np.load(f) as z,np.load(a18/f.name) as ref:
            assert z['start']==s and np.array_equal(z['n'][:,:4],ref['n'])
            order=ref['labels'].tolist()
            q=ref['sums'][:,:,order.index('exact_match_self')]
            ref_loss=-ref['sums'][:,:,order.index('logprob')]
            err0=abs(z['sums'][:,0,:4]-ref_loss).max()
            err1=abs(z['slope'][:,:4]-q).max()
            assert err0<1.e-3 and err1<1.e-4,(err0,err1)
            errors.append([err0,err1])
        if s%512==0:print('A19',index,s,errors[-1],flush=True)
    seal(dest,dict(origin=origin,docs=len(data),metrics=list(METRICS),
                  max_errors_per_doc=np.max(errors,axis=0).tolist()))


if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i))

