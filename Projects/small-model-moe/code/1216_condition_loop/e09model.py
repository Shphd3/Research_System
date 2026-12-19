"""Control which examples can write to the assigned low-rank correction.
Forward and all other derivative paths are identical to the E08 fixed arms.
"""
from common import *
from e09data import PLANS,ALL
from e08data import TOWNS,JOBS,IDX,VOCAB
from e08model import Prefix,KEY,copies,clone
class Writes(Prefix):
    def __init__(self,w,m,z,basis):
        d=w.device;self.w=w
        self.n=len(ALL);self.h=len(PLANS);self.sl=slice(1,None)
        self.p=copies(m,self.n)
        self.D=torch.zeros(self.h,12,96,8,device=d)
        self.proj=basis
        self.u=basis['u'][0].expand(self.h,-1,-1).contiguous()
        self.v=basis['v'][0].expand(self.h,-1,-1).contiguous()
        self.fixed=torch.as_tensor(np.eye(12)[z['mapping']],device=d,dtype=torch.float32)
        self.keys=torch.full((len(VOCAB),len(VOCAB)),-1,dtype=torch.long,device=d)
        for i,town in enumerate(TOWNS):
            for j,job in enumerate(JOBS):self.keys[IDX[town],IDX[job]]=16*i+j
        assert torch.equal(self.keys[w.bank[:,2],w.bank[:,5]],torch.arange(192,device=d).repeat_interleave(4))
        self.calls=torch.zeros(self.h,12,device=d,dtype=torch.float64)
        self.dynamic=torch.tensor(['Prob' in k for k in PLANS],device=d)[:,None]
    def route(self,c,ids):
        return self.fixed[:,self.keys[ids[:,2],ids[:,5]]]
    def step(self,ids,reg,stop,test=False):
        train=list(self.p.values())
        for p in train:p.requires_grad_(True)
        self.D.requires_grad_(test)
        vals,out,c,gate=self.forward(ids[:,:-1])
        target=ids[None,:,1:].expand(self.n,-1,-1)
        x=F.cross_entropy(vals.flatten(0,2),target.flatten(),reduction='none').reshape(self.n,len(ids),14)
        loss=x.mean((1,2))
        grads=torch.autograd.grad(loss.sum(),[*train,out]+([self.D] if test else []))
        with torch.no_grad():
            g=dict(zip(self.p,grads));dy=grads[len(train)][1:,:,11]
            c=c[1:,:,11]
            prob=torch.exp(-x[1:,:,11])
            cut=torch.where(self.dynamic,prob>=.9,stop)
            assert cut.shape==prob.shape
            # A sample contributes R dy (V^T c)^T. Remove every such term from shared O.
            rdy=dy-(dy@self.u)@self.u.transpose(1,2);phi=c@self.v
            each=(rdy[:,:,:,None]*phi[:,:,None,:]).flatten(2)
            raw=each.sum(1).reshape(self.h,96,8)
            g[KEY][1:].sub_(raw@self.v.transpose(1,2))
            dd=torch.bmm((gate*(~cut)[:,:,None]).transpose(1,2),each).view_as(self.D)
            eta=.22/(1 if reg else 13)
            self.calls.add_(gate.double().sum(1))
            if test:
                true_d=grads[-1]
                ref=true_d-self.u[:,None]@(self.u[:,None].transpose(2,3)@true_d)
                got=torch.bmm(gate.transpose(1,2),each).view_as(self.D)
                assert (got-ref).abs().max().item()<1.e-5
                assert torch.allclose(got[:3],dd[:3],atol=1.e-6)
                assert torch.allclose(got.sum(1),raw,atol=1.e-6)
                assert (dd[12:15]==0).all() if reg else (dd[12:15]==got[12:15]).all()
            for k,v in self.p.items():v.add_(g[k],alpha=-eta)
            self.D.add_(dd,alpha=-eta)
            self.D.requires_grad_(False)
            return torch.stack([loss.detach(),torch.full_like(loss,eta)]),torch.stack([cut.float(),prob,each.norm(dim=-1)*eta])
    def save(self):
        return dict(model=self.p,D=self.D,names=ALL,bases=self.proj,counts=self.calls,
                    fixed=self.fixed,main_lr=.22,prob_threshold=.90)
    @classmethod
    def restore(cls,w,z,m,s):
        p=cls(w,m,z,s['bases'])
        p.p=clone(s['model']);p.D=s['D'].detach().clone();p.calls=s['counts'].clone()
        assert s['names']==ALL and torch.equal(s['fixed'],p.fixed) and s['prob_threshold']==.9
        return p
