"""E06. A fixed low-rank residual in one real Attention output projection.
Training label is never an input to the query or its contemporaneous route.
"""
from common import *
from e06data import JOBS,TOWNS,IDX,plans,schedules,other,names
from e05model import calibration
from acquisition.net import copies
import tiny
tiny.HEADS=1
KEY='layers.1.o.weight'
def lr(code,r):
    initial=int(code[1:3])/100.
    return initial*(.1+.45*(1+math.cos(math.pi*(r-32)/32))) if r>32 and code.endswith('late') else initial
@torch.no_grad()
def discover(w,m,dst):
    # calibration also needs grad on model outputs, not on the frozen matrices.
    with torch.enable_grad():
        d=calibration(w,m,dst)['o']
    seen=[]
    def hook(mod,args,y):seen.append(args[0][:,11].detach())
    a=m.layers[1].o.register_forward_hook(hook)
    for ids in w.bank[w.disc]: m(ids[:,:-1])
    a.remove()
    x=torch.cat(seen)
    d['rms']=((x@d['v'][0]).square().sum(-1).mean()).sqrt()
    assert torch.isfinite(d['rms']) and d['rms']>0
    return d
class Arms:
    def __init__(self,w,model,z,proj,shared):
        self.w=w;self.proj=proj;self.n=len(names);self.h=len(plans)
        self.main=shared;self.base=schedules.index(shared)
        d=w.device
        def as_t(x,dt=None):return torch.as_tensor(x,dtype=dt,device=d)
        self.sl=slice(len(schedules),len(schedules)+self.h)
        self.ix=names.index('Upweight')
        self.rates=as_t([[lr(c,r) for c in schedules+[shared]*(self.h+3)] for r in range(1,65)],torch.float32)
        self.mult=as_t([2,2]+[1]*(self.h-2),torch.float32)
        self.p=copies(model,self.n)
        self.D=torch.zeros(self.h,13,96,8,device=d)
        self.b=torch.zeros(2,12,96,device=d)
        self.scale=as_t([1.,.5])*proj['rms']
        at=as_t([int(name=='TownRand') for name in plans])
        self.u=proj['u'][at].contiguous();self.v=proj['v'][at].contiguous()
        self.inv=torch.full((len(IDX),len(IDX)),-1,device=d,dtype=torch.long)
        for j,r in enumerate(JOBS):
            for i,t in enumerate(TOWNS):self.inv[IDX[t],IDX[r]]=16*i+j
        assert torch.equal(self.inv[w.bank[:,2],w.bank[:,5]],torch.arange(192,device=d).repeat_interleave(4))
        self.flag=as_t(z['flag'])
        self.default=as_t(z['default'],torch.long)
        self.prior=as_t(z['prior']);self.posterior=as_t(z['posterior'])
        self.always=self.posterior.clone()
        self.always[1]=self.prior[1]
        self.always[0]=self.prior[1]
        self.always[2:8]=0;self.always[2:8,:,0]=1
        self.counts=torch.zeros(self.h,13,device=d)
    def forward(self,ids,online,override='native'):
        n=self.n;b,t=ids.shape
        key=self.inv[ids[:,2],ids[:,5]]
        flag=self.flag[key] if online else torch.zeros_like(self.flag[key])
        lut=self.posterior if online else self.prior
        if override=='default':
            lut=self.always;flag=torch.zeros_like(flag)
        if override=='off':
            lut=torch.zeros_like(lut);flag=torch.zeros_like(flag)
        gate=lut[:,key]
        p=self.p
        def norm(x,k):return F.layer_norm(x,(96,))*p[k+'.weight'][:,None,None]+p[k+'.bias'][:,None,None]
        def lin(x,k):
            y=torch.bmm(x.flatten(1,2),p[k+'.weight'].transpose(1,2)).reshape(n,b,t,-1)
            if k+'.bias' in p:y=y+p[k+'.bias'][:,None,None]
            return y
        x=p['em.weight'][:,ids]+p['pos.weight'][:,None,:t]
        for j in range(2):
            k=f'layers.{j}.'
            u=norm(x,k+'n1')
            q,r,v=[lin(u,k+a).reshape(n*b,1,t,96) for a in 'qkv']
            c=F.scaled_dot_product_attention(q,r,v,is_causal=True).reshape(n,b,t,96)
            y=lin(c,k+'o')
            if j==1:
                out=y
                y=out.clone()
                phi=torch.bmm(c[self.sl,:,11],self.v)
                d=torch.bmm(gate,self.D.flatten(2)).reshape(self.h,b,96,8)
                add=(d*phi.unsqueeze(2)).sum(-1)
                y[self.sl,:,11]=y[self.sl,:,11]+add
                y[-2:,:,11]=y[-2:,:,11]+self.b[:,key//16]*self.scale[:,None,None]*flag[None,:,None]
            x=x+y
            x=x+lin(F.gelu(lin(norm(x,k+'n2'),k+'mid.0')),k+'mid.2')
        return lin(norm(x,'norm'),'head'),out,c,gate,flag,key
    def step(self,ids,r,regular,check=False):
        params=list(self.p.values())+[self.D,self.b]
        for v in params:v.requires_grad_(True)
        logits,out,c,gate,flag,key=self.forward(ids[:,:-1],r>0)
        gold=ids[None,:,1:].expand(self.n,-1,-1)
        loss=F.cross_entropy(logits.flatten(0,2),gold.flatten(),reduction='none').reshape(self.n,-1).mean(1)
        grads=torch.autograd.grad(loss.sum(),[*params,out])
        with torch.no_grad():
            g=dict(zip(self.p,grads))
            dd,db,dy=grads[-3:]
            # Open-source gradient M(G_s). All other sources in O remain fully shared.
            raw=torch.bmm(dy[self.sl,:,11].transpose(1,2),c[self.sl,:,11])
            gv=torch.bmm(raw,self.v)
            gx=gv-self.u@(self.u.transpose(1,2)@gv)
            cut=gx@self.v.transpose(1,2)
            g[KEY][self.sl].sub_(cut)
            dp=dd-self.u[:,None]@(self.u.transpose(1,2)[:,None]@dd)
            rate=self.rates[r].clone()/(1. if regular else 13.)
            rate[self.ix]*=1+flag[0].float()
            self.counts.add_(gate.sum(1))
            proof={}
            if check:
                assert (flag==flag[0]).all()
                proof['d_sum']=float((dd.sum(1)-gv).abs().max())
                proof['projected_sum']=float((dp.sum(1)-gx).abs().max())
                full=(raw-self.u@(self.u.transpose(1,2)@raw))@self.v@self.v.transpose(1,2)
                proof['low_vs_full']=float((full-cut).abs().max())
                if len(ids)==1:
                    single=(gate[:,:,None,:]@dp.flatten(2)[:,None]).squeeze(1).reshape(-1,96,8)
                    proof['self_full']=float((self.mult[:,None,None]*single-gx).abs().max())
                    town=plans.index('Town')
                    opposite=1 if int(gate[town,0].argmax())==0 else 0
                    proof['separate']=float(dp[town,opposite].abs().max())
                    assert float(gx[town].norm())>0
                assert max(proof.values())<1e-4,proof
            for k,v in self.p.items():v.addcmul_(g[k],-rate.view((-1,)+(1,)*(v.ndim-1)))
            self.D.sub_(dp*(rate[self.sl]*self.mult)[:,None,None,None])
            self.b.sub_(db*rate[-2:,None,None])
        return torch.stack([loss.detach(),rate.detach()]),proof
    @torch.no_grad()
    def evaluate(self,ids,online,override='native'):
        vals=[]
        for b in ids.split(24):
            a,_,_,_,mark,key=self.forward(b[:,:-1],online,override)
            # A simple use of the same one bit. No extra training is credited.
            u=a[self.base].clone()
            default=self.default[key%16]
            u[torch.arange(len(u),device=u.device),11,default]-=30.*mark.float()
            log=torch.cat([a,u[None]],0)
            gold=b[None,:,1:].expand(len(log),-1,-1)
            ce=F.cross_entropy(log.flatten(0,2),gold.flatten(),reduction='none').view_as(gold)
            ans=log[:,:,11];pred=ans.argmax(-1)
            vals.append(torch.stack([ce[:,:,11],(pred==gold[:,:,11]).float(),pred.float(),ce.mean(2)],2))
        return torch.cat(vals,1)
