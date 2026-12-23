import math,os,time,sys
from pathlib import Path
import numpy as np
from replay import boot,torch,gpu,native_sdpa,unit_rms,rep,npdict,merge,hashed
from model import softcap_sdpa,causal_mask
O=Path(os.environ['SW_OUT'])
W=[0,1,2,4,7];last={2:3,4:6,7:9};prev={2:1,4:2,7:4};src={3:2,5:4,6:4,8:7,9:7}
def makeplan(small):
    plans=[]
    for t in [2,4,7]:
        plans+=[('drop',t,0,'KF'),('seg',t,0,'KF'),('rewrite',t,0,'KF')]
        if not small:
            plans += [('seg',t,0,c) for c in ('K','F')]
            plans += [('one',t,r,c) for r in range(t,last[t]+1) for c in ['K','F','KF']]
    if not small:
        for t in src:plans += [('new',t,t,c) for c in ('K','F','KF')]
        for t in [2,4,7,3,5,6,8,9]:
            plans += [(kind,t,t,'K') for kind in ['late','shift','nativeShift']]
    return plans
def label(plan):
    kind,t,r,c=plan
    return f'{kind}{t}'+(f'_{r}' if kind=='one' else '')+'_'+c
def rms(x):return x.square().flatten(1).mean(1).sqrt()
def rel(a,b):return rms(a-b)/rms(b).clamp_min(1.e-12)
class Panel:
    def __init__(self,n,x):
        self.n=n;self.x=x;self.t=x.size(1)
        self.c=n.cos[:,:,:self.t];self.s=n.sin[:,:,:self.t]
        self.m=[causal_mask(self.t,x.device,n.swa_window if t in n.swa_loops else None) for t in range(10)]
        self.snap={};self.u={};self.mem={};self.q={};self.write={}
        self.true=self.run(None)
        assert list(self.write)==W
        self.star={}
        for t,ref in src.items():
            pre=self.snap[ref][2];k,v,f=self.gen(ref,self.u[t],pre)
            self.star[t]=(k,v,f)
        assert torch.equal(self.mem[6][0],self.mem[4][0]) and torch.equal(self.mem[9][1],self.mem[7][1])
    def gen(self,t,u,slots):
        n=self.n;j=n.body_layer_map[t-1] if t else -1
        k,v=n._proj_kv(u,self.c,self.s,n.body_wk[j] if t else n.attn0_wk,n.body_wv[j] if t else n.attn0_wv,t,j)
        if not t:return k,v,v
        ix=W.index(t);ids=[W.index(i) for i in slots]+[ix]
        scores=n.slot_gates[ix-1](u).unflatten(-1,(4,ix+1))
        g=scores[...,ids].softmax(-1).transpose(1,2)
        return k,v,sum(g[...,i:i+1]*value for i,value in enumerate([*slots.values(),v]))
    def project(self,t,u,y):
        n=self.n;j=n.body_layer_map[t-1]
        if not t:return n.attn0_wo(n.og_l0(u)*n.yn_src(y).transpose(1,2).flatten(2))
        gate=n.q_gates[t-1](u).sigmoid().transpose(1,2).unsqueeze(-1)
        a,b=y.chunk(2,-1)
        flat=lambda v:v.transpose(1,2).flatten(2)
        return n.body_wo[j](n.og_body[j](u)*flat((1-gate)*n.yn_src(b))+n.raw_scale[t-1]*flat(gate*n.yn_raw(a)))
    def alt(self,t):
        if t in prev:return self.mem[prev[t]]
        k,_,f=self.star[t];return k,f
    def run(self,plan):
        n=self.n
        if plan:
            kind,site,reader,part=plan
            start=reader or site
            x,s,slots,k,f=self.snap[start]
            slots=slots.copy();s=s.copy()
        else:
            kind='base';site=-1;start=0;x=n.emb(self.x);slots={};s=[unit_rms(x)];k=f=None
        projected=[]
        for t in range(start,10):
            if not plan:self.snap[t]=(x,s.copy(),slots.copy(),k,f)
            j=n.body_layer_map[t-1] if t else -1
            z=x if not t else x+n.tokmix_alpha_attn[t]*n.tok_mixer_attn(t,s)
            u=n.n1[t](z);q=n._proj_q(u,self.c,self.s,n.body_wq[j] if t else n.attn0_wq,t,j)
            if t in W and not(t==site and kind=='drop'):
                inp=self.u[prev[t]] if t==site and kind=='rewrite' else u
                k,v,f=self.gen(t,inp,slots);slots[t]=v;projected.append(t)
                if not plan:self.write[t]=(k,v,f)
            if not plan:self.mem[t]=(k,f);self.u[t]=u;self.q[t]=q
            kk,ff=k,f
            if kind=='seg' and t<=last[site] or kind in ('one','new') and t==reader:
                ko,fo=self.alt(site)
                if 'K' in part:kk=ko
                if 'F' in part:ff=fo
            v=slots[0] if not t else torch.cat((slots[0],ff),-1)
            y=(native_sdpa if t else softcap_sdpa)(q,kk,v,self.m[t])
            if kind in ('late','shift','nativeShift') and t==reader:
                half=self.t//2
                alt=k if kind=='nativeShift' else self.alt(site)[0]
                if kind!='late':alt=torch.cat((alt[:,:,:half].roll(1,2),alt[:,:,half:]),2)
                y2=native_sdpa(q[:,:,half:],alt,v,self.m[t][half:])
                y=torch.cat((y[:,:,:half],y2),2)
            x=x+self.project(t,u,y)
            z=x if not t else x+n.tokmix_alpha_ffn[t]*n.tok_mixer_ffn(t,s)
            x=x+n.ffn(n.n2[t](z),t,n.shared_stage_map[t])
            s.append(unit_rms(x))
        if plan:
            assert projected==[t for t in W if t>=start and not (kind=='drop' and t==site)]
            assert list(slots)==[t for t in W if not (t==site and kind=='drop')]
        return x
    def diag(self,t,idx):
        q=self.q[t][:,:,idx];m=self.m[t][idx]
        k,f=self.mem[t];ko,fo=self.alt(t)
        sc=q@rep(k).transpose(-2,-1)/math.sqrt(128)
        alt=q@rep(ko).transpose(-2,-1)/math.sqrt(128)
        z=(alt-sc)*m
        z=(z-z.sum(-1,keepdim=True)/m.sum(-1,keepdim=True))*m
        a=sc.masked_fill(~m,-torch.inf).softmax(-1);b=alt.masked_fill(~m,-torch.inf).softmax(-1)
        u=self.u[t][:,idx]
        v0=self.write[0][1];v=torch.cat((v0,f),-1)
        read=lambda w,x:w@rep(x)
        base=read(a,v);konly=read(b,v);fonly=read(a,torch.cat((v0,fo),-1))
        proj=lambda r:self.project(t,u,r)
        o=proj(base)
        return dict(score=(z.square().sum(-1)/m.sum(-1)).mean((1,2)).sqrt(),tv=.5*(a-b).abs().sum(-1).mean((1,2)),readK=rel(konly,base),readF=rel(fonly,base),outK=rel(proj(konly),o),outF=rel(proj(fonly),o))
@torch.no_grad()
def batch(n,f,keys,y,idx,first,small):
    p=Panel(n,keys)
    def lp(h):return n.head(n.nf(h[:,idx])).log_softmax(-1)
    ref=lp(p.true)
    loss=lambda z:-z.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    data={'ref':loss(ref),'top':ref.argmax(-1),'y':y}
    if first:
        f.__globals__['last']=torch.full((len(y),),keys.size(1)-1,device=y.device,dtype=torch.long)
        h=f(n,keys)[7]
        err=(loss(lp(h))-data['ref']).abs().mean()
        print('native MAE',err.item(),flush=True);assert err<.0001
        assert torch.equal(p.mem[3][0],p.mem[2][0])
    if not small:
        for t in range(1,10):
            for v,w in zip('KVF',p.write[t] if t in W else p.star[t]):data[f'basis_{v}{t}']=w
        for t in range(2,10):
            for k,v in p.diag(t,idx).items():data[f'{k}_{t}']=v
    for plan in makeplan(small):
        lab=label(plan);log=lp(p.run(plan))
        data['n_'+lab]=loss(log);data['kl_'+lab]=(ref.exp()*(ref-log)).sum(-1)
        data['top_'+lab]=log.argmax(-1)
    for s in ('K','F','KF'):
        if s=='KF':assert torch.equal(data['n_drop7_KF'],data['n_seg7_KF'])
    return npdict(data)
if __name__=='__main__':
    n,f=boot('base-61036')
    assert n.ref_set=={1,2,4,7} and n.body_layer_map==[0,0,0,1,1,1,2,2,2]
    for name in sys.argv[1:]:
        start=time.monotonic();target=O/(name+'_raw.npz')
        assert not target.exists()
        a=gpu(np.load(O/(name+'.npz'))['ids'])
        if name in ('m32','m24'):
            x=a;idx=slice(-9,-1);y=a[:,-8:]
        else:
            x=a[:,:-1];idx=slice(-32,None);y=a[:,-32:]
        width={'main':128,'hold':128,'long':512,'pilot':128,'m32':32,'m24':24}[name]
        assert x.shape[1]==width and y.shape[1]==(8 if width<128 else 32)
        assert torch.equal(a[:,1:x.shape[1]+1][:,idx],y) if width>=128 else torch.equal(a[:,1:][:,-8:],y)
        assert torch.equal(x[:,idx],a[:,-y.shape[1]-1:-1])
        chunks=[];bs=min(64,4096//x.size(1))
        for i in range(0,len(x),bs):
            z=batch(n,f,x[i:i+bs],y[i:i+bs],idx,i==0,name=='long')
            mats={key:z.pop(key) for key in list(z) if key.startswith('basis_')}
            if mats:np.savez(O/f'{name}_proj{i}.npz',**mats)
            chunks.append(z)
            print(name,i,len(x),round(time.monotonic()-start,2),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        merge(target,chunks);print('done',name,hashed(target),flush=True)
