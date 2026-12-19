"""One batch dimension per independently updated arm. Forward sees prefix tokens only."""
from common import *
from e08data import ALL,PLANS,DENSE,TRAINED,TOWNS,JOBS,VOCAB,IDX
from e06model import KEY
from acquisition.net import copies,clone
class Prefix:
    def __init__(self,w,m,z,basis):
        d=w.device;self.w=w
        self.n=len(ALL); self.k=len(PLANS);self.h=self.k+len(TRAINED);self.sl=slice(len(DENSE),None)
        self.p=copies(m,self.n)
        self.D=torch.zeros(self.h,12,96,8,device=d)
        self.proj=basis
        rr=np.random.default_rng([w.seed,608,5])
        def gate(n):return torch.tensor(rr.normal(0,1/math.sqrt(n),(12,n)),device=d,dtype=torch.float32).repeat(2,1,1)
        self.Wc=gate(96);self.Wf=gate(28)
        self.initial=[self.Wc.clone(),self.Wf.clone()]
        self.experts=list(PLANS)+list(TRAINED)
        def mat(a):return torch.as_tensor(a,dtype=torch.float32,device=d)
        self.gate_multiplier=mat([1.,.1])[:,None,None]
        self.rates=mat([.16,.22,.28,.34]+[.22]*self.h)
        self.frac=mat([.5 if key=='Half' else 1. for key in self.experts])
        self.delta_lr=self.frac*mat([1.]*self.k+[2.]*len(TRAINED))
        choice=[int(k=='TownRandom') for k in self.experts]
        self.u=basis['u'][choice].contiguous()
        self.v=basis['v'][choice].contiguous()
        self.fixed=mat(np.eye(12)[z['groups']])
        self.keys=torch.full((len(VOCAB),len(VOCAB)),-1,dtype=torch.long,device=d)
        for i,town in enumerate(TOWNS):
            for j,job in enumerate(JOBS):self.keys[IDX[town],IDX[job]]=i*16+j
        assert torch.equal(self.keys[w.bank[:,2],w.bank[:,5]],torch.arange(192,device=d).repeat_interleave(4))
        self.fields=mat(np.c_[np.eye(12)[np.arange(192)//16],np.eye(16)[np.arange(192)%16]])*math.sqrt(48)
        self.calls=torch.zeros(self.h,12,device=d,dtype=torch.float64)
    def route(self,c,ids):
        key=self.keys[ids[:,2],ids[:,5]]
        fixed=self.fixed[:,key]
        normalized=F.normalize(c[-4:-2],dim=-1,eps=1.e-7)*math.sqrt(96)
        scores=torch.cat([torch.bmm(normalized,self.Wc.transpose(1,2)),
             torch.bmm(self.fields[key].expand(2,-1,-1),self.Wf.transpose(1,2))])
        best,idx=scores.topk(2,dim=-1)
        mix=torch.zeros_like(scores).scatter(2,idx,torch.softmax(best,dim=-1))
        return torch.cat([fixed,mix])
    def forward(self,ids,mode='native'):
        n=self.n;b,t=ids.shape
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
                gate=self.route(c[:,:,11],ids)
                if mode=='off':gate=gate*0
                elif mode=='shift':gate=gate.roll(1,2)
                else:assert mode=='native'
                phi=torch.bmm(c[self.sl,:,11],self.v)
                d=torch.bmm(gate,self.D.flatten(2)).reshape(self.h,b,96,8)
                y[self.sl,:,11]=y[self.sl,:,11]+(d*phi.unsqueeze(2)).sum(-1)
            x=x+y
            x=x+lin(F.gelu(lin(norm(x,k+'n2'),k+'mid.0')),k+'mid.2')
        return lin(norm(x,'norm'),'head'),out,c,gate
    def step(self,ids,reg,check=False):
        train=list(self.p.values())+[self.D,self.Wc,self.Wf]
        for p in train:p.requires_grad_(True)
        vals,out,c,gate=self.forward(ids[:,:-1])
        target=ids[None,:,1:].expand(self.n,-1,-1)
        loss=F.cross_entropy(vals.flatten(0,2),target.flatten(),reduction='none').reshape(self.n,-1).mean(1)
        grads=torch.autograd.grad(loss.sum(),[*train,out])
        with torch.no_grad():
            g=dict(zip(self.p,grads))
            dd,wc,wf,dy=grads[-4:]
            raw=torch.bmm(dy[self.sl,:,11].transpose(1,2),c[self.sl,:,11])
            gv=torch.bmm(raw,self.v)
            gx=gv-self.u@(self.u.transpose(1,2)@gv)
            cut=gx@self.v.transpose(1,2)
            g[KEY][self.sl].sub_(cut*self.frac[:,None,None])
            dp=dd-self.u[:,None]@(self.u.transpose(1,2)[:,None]@dd)
            eta=self.rates/(1. if reg else 13.)
            self.calls.add_(gate.double().sum(1))
            proof={}
            if check:
                proof['gate_sum']=float((gate.sum(2)-1).abs().max())
                proof['d_sum']=float((dd.sum(1)-gv).abs().max())
                proof['projected_sum']=float((dp.sum(1)-gx).abs().max())
                proof['select']=float(((raw-self.u@(self.u.transpose(1,2)@raw))@self.v@self.v.transpose(1,2)-cut).abs().max())
                assert torch.equal((gate[:self.k]!=0).sum(2),torch.ones_like(gate[:self.k,:,0],dtype=torch.long))
                assert ((gate[self.k:]>0).sum(2)==2).all()
                if len(ids)==1:
                    match=(gate[:self.k,:,None,:]@dp[:self.k].flatten(2)[:,None]).reshape(self.k,96,8)
                    proof['same']=float((match-gx[:self.k]).abs().max())
                    proof['different']=float((dp[:self.k]*(1-gate[:self.k,:,0:12].transpose(1,2).unsqueeze(-1))).abs().max())
                    assert gx[0].norm()>0
                assert max(proof.values())<1e-4,proof
                proof['router_grad']=[float(wc.norm()),float(wf.norm())]
            for k,v in self.p.items():v.addcmul_(g[k],-eta.view((-1,)+(1,)*(v.ndim-1)))
            self.D.sub_(dp*(self.delta_lr*eta[self.sl])[:,None,None,None])
            self.Wc.sub_(wc*self.gate_multiplier*eta[-1])
            self.Wf.sub_(wf*self.gate_multiplier*eta[-1])
        return torch.stack([loss.detach(),eta.detach()]),proof
    @torch.no_grad()
    def evaluate(self,ids,mode='native'):
        vals=[];gates=[]
        for b in ids.split(24):
            logits,_,_,route=self.forward(b[:,:-1],mode)
            gold=b[None,:,1:].expand(self.n,-1,-1)
            ce=F.cross_entropy(logits.flatten(0,2),gold.flatten(),reduction='none').view_as(gold)
            pred=logits[:,:,11].argmax(-1)
            vals.append(torch.stack([ce[:,:,11],(pred==gold[:,:,11]).float(),pred.float(),ce.mean(2)],2))
            gates.append(route)
        return torch.cat(vals,1),torch.cat(gates,1)
    def save(self):
        return dict(model=self.p,D=self.D,Wc=self.Wc,Wf=self.Wf,base='D22',names=ALL,bases=self.proj,
               counts=self.calls,rates=self.rates,fixed=self.fixed,gate_factor=self.gate_multiplier)
    @classmethod
    def restore(cls,w,z,m,s):
        out=cls(w,m,z,s['bases']);out.p=clone(s['model'])
        for k in ('D','Wc','Wf'):setattr(out,k,s[k].detach().clone())
        out.calls=s['counts'].clone()
        assert s['names']==ALL and torch.equal(s['fixed'],out.fixed) and torch.equal(s['rates'],out.rates)
        assert torch.equal(s['gate_factor'],out.gate_multiplier)
        return out
