"""Vectorised paired models. Interventions affect one real projection at layer 2.
The first axis is the treatment, not a data parallel group.
"""
from common import *
from e05data import rates
from acquisition.net import copies,clone
import tiny
tiny.HEADS=1
from split import basis,library,partition
from world import JOBS,IDX,TOWNS
from tiny import objective
SLOTS={'o':slice(11,12),'k':slice(5,12)}
KEY={a:f'layers.1.{a}.weight' for a in 'ok'}
TYPES=['Select','Half','RandomGate','Shuffle','RandomPart','Match','Full']

def norm2(t,axis):return (t*t).sum(axis)
def project(g,u,v,kind):
    """Project the final matrix dimensions, with leading sample dimensions preserved."""
    h=u@(u.transpose(-2,-1)@g)
    if kind=='k':return h
    return ((g-h)@v)@v.transpose(-2,-1)

def calibration(w,m,dst):
    """Warm-only bases. Hook exactly the ordinary input and output of O or K."""
    output={}; meta={}
    for j,kind in enumerate('ok'):
        layer=getattr(m.layers[1],kind)
        u,s,v=basis(layer.weight)
        capture={}
        def hook(mod,args,y):
            capture['x']=args[0];capture['y']=y
        h=layer.register_forward_hook(hook)
        grads=[];acts=[];derivs=[]
        for ids in w.bank[w.disc]:
            z=m(ids[:,:-1])
            loss=objective(z,ids)
            x=capture['x'].detach()
            delta=torch.autograd.grad(loss,capture['y'])[0]
            pos=SLOTS[kind]
            g=delta[:,pos].flatten(0,1).T@x[:,pos].flatten(0,1)
            gt=delta.flatten(0,1).T@x.flatten(0,1)
            derivs.append(((gt@v)*u).sum(0))
            grads.append(g); acts.append(x@v)
        h.remove()
        act=torch.cat(acts);gg=torch.stack(grads)
        assert act.shape==(192,14,96)
        idx,scores,th=library(s,act,torch.stack(derivs))
        e=idx['E'].cpu().numpy()
        rng=np.random.default_rng([w.seed,44,j])
        ids=np.stack([np.sort(rng.choice(96,8,replace=False)) for _ in range(257)])
        ids=np.concatenate([e[None],ids],0)
        us=u.T[torch.tensor(ids,device=w.device)].transpose(-1,-2).contiguous()
        vs=v.T[torch.tensor(ids,device=w.device)].transpose(-1,-2).contiguous()
        q=project(gg[None],us[:,None],vs[:,None],kind)
        den=gg.square().sum()
        energy=(q.square().sum((1,2,3))/den.clamp_min(1.e-16)).cpu().numpy()
        err=np.abs(energy-energy[0])
        err[:2]=np.inf
        err[np.all(ids==np.sort(e),axis=1)]=np.inf
        best=int(err.argmin()) if min(float(den),float(energy[0]))>=1e-12 else 1
        use=[0,1,best]
        output[kind]=dict(u=us[use].contiguous(),v=vs[use].contiguous())
        meta[kind]=dict(ids=ids[use].tolist(),intersection=[len(set(e)&set(ids[a])) for a in use],
            energy=energy[use].tolist(),match_relative_error=float(abs(energy[best]-energy[0])/max(energy[0],1e-15)),
            selected_from=best,denominator=float(den),S=s.cpu().tolist(),discovery_scores={k:v0.cpu().tolist() for k,v0 in scores.items() if k in 'FEST'})
        assert not q.requires_grad
    write(dst/'basis.json',meta)
    return output
def gate_stats(w,gates):
    out=[]
    for a,g in zip(['Ideal','RandomGate','Shuffle'],gates):
        r=w.rare
        shared=[2*g[z]@g[w.reg[w.reg%16==z%16]].mean(0) for z in r]
        out.append(dict(mode=a,overlap=float(np.mean(shared)),exception_load=g[r].mean(0).tolist(),regular_load=g[w.reg].mean(0).tolist()))
    assert out[0]['overlap']==0.
    return out

class Compare:
    def __init__(self,world,model,pack,proj,eta):
        self.w=world;self.proj=proj
        self.names=[f'Dense_{x:.2f}' for x in rates]+[a+'_'+k for a in 'ok' for k in TYPES]
        self.n=len(self.names);self.a=len(rates);self.h=len(TYPES)
        self.base=rates.index(eta)
        d=world.device
        self.rates=torch.tensor([*rates,*([eta]*(2*self.h))],device=d)
        self.p=copies(model,self.n)
        self.ids={a:slice(self.a+i*self.h,self.a+(i+1)*self.h) for i,a in enumerate('ok')}
        self.D={a:torch.zeros(self.h,4,96,96,device=d) for a in 'ok'}
        self.modes=torch.tensor([0,0,1,2,0,0,0],device=d)
        self.which=torch.tensor([0,0,0,0,1,2,0],device=d)
        self.lut=torch.tensor(pack['gates'],device=d)[self.modes]
        self.expert=torch.tensor([1,0,1,1,1,1,1],device=d,dtype=torch.float32)
        self.shared=torch.tensor([1,.5,1,1,1,1,1],device=d,dtype=torch.float32)
        self.full=torch.tensor([False]*6+[True],device=d)
        self.ub={a:proj[a]['u'][self.which] for a in 'ok'}
        self.vb={a:proj[a]['v'][self.which] for a in 'ok'}
        self.inv=torch.full((len(IDX),len(IDX)),-1,device=d,dtype=torch.long)
        for i,t in enumerate(TOWNS):
            for j,r in enumerate(JOBS):
                self.inv[IDX[t],IDX[r]]=16*i+j
        cells=self.inv[world.bank[:,2],world.bank[:,5]]
        assert torch.equal(cells,torch.arange(192,device=d).repeat_interleave(4))
        self.rho={a:torch.zeros(2,4,device=d,dtype=torch.float64) for a in 'ok'}
        self.eff={a:torch.zeros(self.h,4,device=d,dtype=torch.float64) for a in 'ok'}
        self.count=torch.zeros(self.h,2,4,device=d,dtype=torch.float64)
    def part(self,g,a):
        z=project(g,self.ub[a][:,None],self.vb[a][:,None],a)
        return torch.where(self.full[:,None,None,None],g,z)
    def forward(self,ids,trace=False):
        # IDs are common to every arm. The route cannot see the item token or any suffix.
        p,n=self.p,self.n
        b,t=ids.shape
        gate=self.lut[:,self.inv[ids[:,2],ids[:,5]]]
        aux={}
        def norm(x,k):return F.layer_norm(x,(96,))*p[k+'.weight'][:,None,None]+p[k+'.bias'][:,None,None]
        def lin(x,k,kind=None):
            y=torch.bmm(x.flatten(1,2),p[k+'.weight'].transpose(1,2)).reshape(n,b,t,-1)
            if k+'.bias' in p:y=y+p[k+'.bias'][:,None,None]
            if kind is not None:
                loc=SLOTS[kind];select=self.ids[kind]
                xs=x[select,:,loc]
                mats=torch.bmm(gate,self.D[kind].flatten(2)).view(-1,96,96)
                delta=torch.bmm(xs.flatten(0,1),mats.transpose(1,2)).view_as(xs)
                if trace:aux[kind]=(x,y)
                # CopySlices keeps the upstream gradient for the base and the residual.
                z=y.clone()
                z[select,:,loc]=z[select,:,loc]+delta
                return z
            return y
        x=p['em.weight'][:,ids]+p['pos.weight'][:,None,:t]
        for i in range(2):
            k=f'layers.{i}.'
            u=norm(x,k+'n1')
            q=lin(u,k+'q').reshape(n*b,1,t,96)
            key=lin(u,k+'k','k' if i else None).reshape(n*b,1,t,96)
            val=lin(u,k+'v').reshape(n*b,1,t,96)
            c=F.scaled_dot_product_attention(q,key,val,is_causal=True).reshape(n,b,t,96)
            x=x+lin(c,k+'o','o' if i else None)
            x=x+lin(F.gelu(lin(norm(x,k+'n2'),k+'mid.0')),k+'mid.2')
        logits=lin(norm(x,'norm'),'head')
        return logits,aux,gate
    def step(self,ids,role,collect=False):
        # Accommodate one or thirteen examples. Independent arm means must be summed.
        params=[*self.p.values(),*self.D.values()]
        for v in params:v.requires_grad_(True)
        logits,aux,gate=self.forward(ids[:,:-1],True)
        gold=ids[None,:,1:].expand(self.n,-1,-1)
        loss=F.cross_entropy(logits.flatten(0,2),gold.reshape(-1),reduction='none').view(self.n,-1).mean(1)
        allg=torch.autograd.grad(loss.sum(),[*params,aux['o'][1],aux['k'][1]])
        g=dict(zip(self.p,allg))
        scale=self.rates/(13 if role==0 else 1)
        check={}
        with torch.no_grad():
            self.count[:,role]+=gate.sum(1)
            for i,a in enumerate('ok'):
                key=KEY[a];sl=self.ids[a];loc=SLOTS[a]
                # The unprojected expert gradients sum to G_open at identical loss reduction.
                ge=allg[len(self.p)+i]
                x=aux[a][0][:,:,loc].flatten(1,2)
                dy=allg[-2+i][:,:,loc].flatten(1,2)
                gs=torch.bmm(dy.transpose(1,2),x)
                gm=self.part(ge,a)
                if collect:
                    err=float((ge.sum(1)-gs[sl]).abs().max())
                    assert err<1e-4,(a,err)
                    err2=float((self.part(gm,a)-gm).abs().max())
                    assert err2<1e-4
                    check[a]=dict(sum_err=err,project_err=err2)
                delta=gs[self.base]
                ref=project(delta,self.proj[a]['u'],self.proj[a]['v'],a)
                self.rho[a][role]+=torch.cat([delta.square().sum().view(1),norm2(ref,(-2,-1))])
                gd=g[key][sl]
                raw=norm2(gd,(-2,-1))
                gd.sub_(gm.sum(1)*self.shared[:,None,None])
                change=-2*gm*(self.expert*scale[sl])[:,None,None,None]
                self.D[a].add_(change)
                self.eff[a]+=torch.stack([raw,norm2(gm.sum(1),(-2,-1)),norm2(gd,(-2,-1))*scale[sl]**2,norm2(change,(1,2,3))],1)
            for k,v in self.p.items():
                v.addcmul_(g[k],-scale.reshape((-1,)+(1,)*(v.ndim-1)))
        return loss.detach(),check
    @torch.no_grad()
    def evaluate(self,ids):
        vals=[]
        for b in ids.split(24):
            z=self.forward(b[:,:-1])[0]
            gold=b[None,:,1:].expand(self.n,-1,-1)
            ce=F.cross_entropy(z.flatten(0,2),gold.reshape(-1),reduction='none').view_as(gold)
            ans=z[:,:,11];pred=ans.argmax(-1)
            vals.append(torch.stack([ce[:,:,11],(pred==gold[:,:,11]).float(),pred.float(),ce.mean(2)],2))
        return torch.cat(vals,1)
