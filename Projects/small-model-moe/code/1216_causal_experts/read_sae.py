"""A17. Sparse reconstruction of the hidden states immediately before a frozen query."""
import json
import shutil
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from util import HERE, ROOT, sha, seal, save
from sae_fit import fit, check, fingerprint
from sae_real import load_one
from english_pair import inputs
from confirm import restore
from real_results import verify, dump

SEEDS=(181,182)
WIDTH=1024
K=32
TRAIN=4096
FILES=('read_sae.py','sae_fit.py','topk_sae.py','sae_real.py','english_pair.py')


class QueryLoss:
    """No next-token targets. Equally weight normalized state and centered-logit losses."""
    @torch.no_grad()
    def __init__(self,m,x):
        q=m.assoc_qnet.weight.detach().float()
        self.w=q-q.mean(0)
        self.recon_scale=1./x.var(0,unbiased=False).mean().item()
        self.logit_scale=1./F.linear(x,self.w).var(0,unbiased=False).mean().item()
        self.meta=dict(operator='centered assoc_qnet',sha=fingerprint(self.w),slots=len(q))

    def __call__(self,residual,idx):
        return F.linear(residual,self.w).square().mean()


@torch.no_grad()
def states(m,docs):
    assert len(docs)%32==0
    h=torch.empty(len(docs),256,256,device='cuda',dtype=torch.float32)
    for s in range(0,len(docs),32):
        x=torch.from_numpy(docs[s:s+32,:-1].astype('int64')).cuda()
        with torch.autocast('cuda',torch.bfloat16):
            hidden=m.encode(x)
            if s==0:
                trace=m.traces(x)[-1]
                assert torch.equal(trace['queries'],m.assoc_qnet(hidden).float().softmax(-1))
        h[s:s+32].copy_(hidden)
    return h.flatten(0,1)


def restore_frozen(index):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    docs,tok,z,model=inputs(index)
    assert json.load(open(model.parents[2]/'execution_certificate.json'))['job']['state']=='SUCCEEDED'
    m=restore(model).eval().requires_grad_(False)
    assert m.dim==256 and len(m.blocks)==4 and m.assoc_experts==8
    return docs,tok,z,model,m


def run(index):
    d=ROOT/f'a17_fit_{index}'
    d.mkdir(exist_ok=True)
    assert not (d/'manifest.json').exists()
    ds=ROOT/'text'
    verify(ds)
    docs,tok,z,model,m=restore_frozen(index)
    origin=dict(checkpoint=str(model),lm=sha(model/'final.pt'),corpus=sha(ds/'manifest.json'),
      assets=sha(ROOT/'checks/a17_inputs.json'),hook='encode final RMSNorm output, input to assoc_qnet',
      partition='train[0:4096] fit, dev[0:2048] reconstruction, dev[2048:4096] previously matched transfer',
      device=torch.cuda.get_device_name(),scripts={name:sha(HERE/name) for name in FILES})
    if (d/'origin.json').exists():assert origin==json.load(open(d/'origin.json'))
    else:
        for name in FILES:shutil.copy(HERE/name,d)
        save(d/'origin.json',origin)
    x=states(m,np.load(ds/'train.npy',mmap_mode='r')[:TRAIN])
    dev=states(m,np.load(ds/'dev.npy')[:2048])
    assert x.shape==(1048576,256) and dev.shape==(524288,256)
    metric=QueryLoss(m,x)
    if not (d/'bases.pt').exists():
        gram=torch.zeros(256,256,device='cuda',dtype=torch.float64)
        mu=x.mean(0)
        for t in x.split(8192):
            r=(t-mu).double()
            gram+=r.T@r
        eig,V=torch.linalg.eigh(gram/len(x))
        assert torch.isfinite(eig).all() and eig[0]>=-1.e-8
        random=torch.linalg.qr(torch.randn(256,256,generator=torch.Generator().manual_seed(191717),
                                            dtype=torch.float64)).Q.T.float()
        torch.save(dict(components=V.T.flip(0).float().cpu(),eigenvalues=eig.flip(0).cpu(),
                    mean=mu.cpu(),random=random),d/'bases.pt')
    rows=[]
    for kind in ('mse','score'):
        for seed in SEEDS:
            p=d/f'{kind}_{seed}'
            if p.exists() and not (p/'manifest.json').exists():
                old=ROOT/'interruptions'/f'a17_fit_{index}_{p.name}_{time.time_ns()}'
                p.rename(old)
                print('preserved interruption',old)
            if not p.exists():
                p.mkdir()
                args=dict(seed=seed,width=WIDTH,k=K,epochs=3,batch=2048,lr=.002,provenance=origin,
                          metric=None if kind=='mse' else metric)
                fit(x,p/'smoke',smoke=True,**args)
                a=fit(x,p/'fit',**args)
                re=load_one(p)
                assert all(torch.equal(v,re.state_dict()[k]) for k,v in a.state_dict().items())
                stats,n,mass=check(a,dev)
                np.savez(p/'dev.npz',counts=n.cpu().numpy(),mass=mass.cpu().numpy())
                row=dict(model=model.name,seed=seed,variant=kind,**stats)
                print(row,flush=True)
                save(p/'summary.json',row)
                seal(p,dict(seed=seed,objective=kind))
            verify(p)
            rows.append(json.load(open(p/'summary.json')))
    dump(d/'summary.csv',rows)
    seal(d,origin)


if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i))

