"""A22. Does credit of a provisional prediction help choose where to write its revealed error?"""
import json
import shutil
import sys
import numpy as np
import torch

from read_sae import restore_frozen
from transfer import create
from real_results import previous,verify
from util import HERE,ROOT,save,sha,seal

METRICS=['all','new','seen','tail','common','choice','choice_all_unseen']
ARMS={
    'base':('post','none',0),
    'gain':('post','gain',25),
    'oppose':('post','oppose',25),
    'roll':('post','roll',25),
    'share':('post','share',25),
    'grad':('post','grad',25),
    'prior':('prior','gain',25),
    'unscaled':('unscaled','gain',25),
    'observed':('observed','gain',25),
    **{f'step{a}':('post','gain',a) for a in (5,10,50,100)}
}


def setup(i):
    docs,_,_,path,ref=restore_frozen(i)
    cfg=json.load(open(path/'config.json'))['arch']
    assert cfg['arm'].count('assoc_')==1
    cfg['arm']=cfg['arm'].replace('assoc_','credit_post_gain_25_assoc_')
    m=create(**cfg).eval().requires_grad_(False).cuda()
    m.load_state_dict(ref.state_dict(),strict=True)
    return path,docs,m,ref


def test_prediction(ref,m,x,y):
    refp=ref.predict(x)
    base=m.predict(x,disable='nocredit')
    torch.testing.assert_close(base,refp,rtol=0.,atol=0.)
    pred=m.predict(x)
    for n in (1,7,61,147,255):
        future=x.clone()
        future[:,n:]=(future[:,n:]+187)%m.vocab
        other=m.predict(future)
        for k in (0,1):
            torch.testing.assert_close(pred[k][:,:n],other[k][:,:n],atol=0.,rtol=0.)
        torch.testing.assert_close(pred[2][:,:,:n],other[2][:,:,:n],atol=0.,rtol=0.)
    p=m.distribution(pred,x)
    torch.testing.assert_close(p.sum(-1),torch.ones_like(x,dtype=p.dtype),atol=5.e-6,rtol=0.)
    expected=p.gather(-1,y[...,None]).squeeze(-1)
    torch.testing.assert_close(expected,m.target(pred,x,y).exp(),atol=4.e-6,rtol=5.e-6)
    # FP32 on small and large shapes avoids changing the BF16 matrix kernel.
    with torch.autocast('cuda',enabled=False):
        p=m.predict(x[:4])[0]
        errs=[]
        for n in (1,11,64,113,209):
            short=m.predict(x[:4,:n])[0]
            errs.append(float((short-p[:,:n]).abs().max()))
            torch.testing.assert_close(short,p[:,:n],atol=.00035,rtol=.00003)
    return errs


@torch.no_grad()
def compute(m,ref,rows,rare,check):
    b=torch.as_tensor(rows.astype('int64'),device='cuda')
    x,y=b[:,:-1],b[:,1:]
    m.credit_source,m.credit_mode,m.credit_amount='post','gain',.25
    with torch.autocast('cuda',torch.bfloat16):
        errors=test_prediction(ref,m,x,y) if check else []
        capture={}
        def save_head(name):
            def fn(mod, inp, out):capture[name]=out.float()
            return fn
        hooks=[m.assoc_knet.register_forward_hook(save_head('keys')),
              m.lm_head.register_forward_hook(save_head('scores'))]
        try:
            common,parts,d=m.traces(x,disable='nocredit')
        finally:
            for hook in hooks:hook.remove()
        # Full equality on every document before applying any treatment.
        old=ref.predict(x)
        torch.testing.assert_close(parts,old,atol=0.,rtol=0.)
        keys,z=capture['keys'],capture['scores']
        D,u,r,q,v=[d[k] for k in ('D','u','r','queries','values')]
        virgin=~torch.zeros_like(z,dtype=torch.uint8).scatter_(-1,x[...,None],1).cummax(1).values.bool()
        fresh=virgin.gather(-1,y[...,None]).squeeze(-1)
        assert np.array_equal(fresh.cpu().numpy(),~previous(rows,m.vocab))
        tail=rare[y]
        first=tail&fresh
        masks=torch.stack([torch.ones_like(first),first,tail&~fresh,tail,~tail],-1)
        n=masks.sum(1)
        n=torch.cat([n,n[:,1:2].expand(-1,2)],1)
        can=virgin[first]
        low=can&rare[None]
        all_losses=[]
        for name,(src,mode,amount) in ARMS.items():
            if name=='base':pred=parts
            else:
                m.credit_source,m.credit_mode,m.credit_amount=src,mode,amount/100.
                values,_,_=m.reroute_writes(common,x,D,u,r,q,v,keys,set())
                delta=m.revise(u,r,q,values)
                logp=(z+(delta@m.study_u.T).float()).log_softmax(-1)
                pred=(logp,common[1],common[2])
                if check:
                    torch.testing.assert_close(pred,m.predict(x),atol=0.,rtol=0.)
            raw=-m.target(pred,x,y)
            a=pred[0][first]
            observed=a.gather(-1,y[first].unsqueeze(-1)).squeeze(-1)
            cols=[(raw[...,None]*masks).sum(1,dtype=torch.float64)]
            for eligible in [low,can]:
                sel=torch.zeros_like(raw)
                sel[first]=a.masked_fill(~eligible,-torch.inf).logsumexp(1)-observed
                if check:assert torch.all(sel>=-.0001)
                cols.append(sel.sum(1,dtype=torch.float64,keepdim=True))
            all_losses.append(torch.cat(cols,1))
    out=torch.stack(all_losses,1)
    assert torch.isfinite(out).all()
    return out.cpu().numpy(),n.cpu().numpy(),errors

def run(i):
    path,docs,m,ref=setup(i)
    ds=ROOT/'text'
    verify(ds)
    dst=ROOT/f'a22_{i}'
    dst.mkdir(exist_ok=True)
    assert not (dst/'manifest.json').exists()
    files=['frozen_credit.py','credit_memory.py','credit_pool.py','test_credit_memory.py',
           'test_credit_limits.py','associative.py','matched.py','read_sae.py']
    origin=dict(checkpoint=sha(path/'final.pt'),source=str(path),data=sha(ds/'manifest.json'),
            checks=sha(ROOT/'checks/a22_inputs.json'),scripts={a:sha(HERE/a) for a in files})
    if (dst/'origin.json').exists():assert json.load(open(dst/'origin.json'))==origin
    else:
        for a in files:shutil.copy(HERE/a,dst)
        save(dst/'origin.json',origin)
    data=np.load(ds/'dev.npy')
    assert len(data)==4096 and np.array_equal(data[2048:],docs)
    rare=torch.tensor(np.load(ds/'groups.npy')>=2,device='cuda')
    for start in range(0,len(data),32):
        f=dst/f'part{start:04d}.npz'
        if f.exists():continue
        scores,n,errors=compute(m,ref,data[start:start+32],rare,start==0)
        if not start:
            print(i,'checks',errors,flush=True)
            save(dst/'checks.json',dict(prefix_max=errors,unchanged_at_zero=True,
                        probes=[1,7,61,147,255],exact_replay=list(ARMS)))
        with f.with_suffix('.partial').open('wb') as fd:
            np.savez(fd,sums=scores,n=n,labels=np.asarray(list(ARMS)),start=start)
        f.with_suffix('.partial').rename(f)
        if start%512==0:print('A22',i,start,flush=True)
    seal(dst,dict(origin=origin,metrics=METRICS,arms=ARMS,docs=4096))


if __name__=='__main__':
    for arg in sys.argv[1:]:run(int(arg))

