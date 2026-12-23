"""H19. Change only the cache delivered to the selected reader(s). Full suffix replay."""
import os,ast,sys,json,math,time,gc
from pathlib import Path
import torch,numpy as np
from torch.nn import functional as F
from run19 import Panel,rep,rel,rms,softcap_sdpa,native_sdpa,unit_rms,causal_mask,gpu
from engine import flex,setup,build_model,npdict,merge
from replay import hashed
L=Path(os.environ['WL']);O=Path(os.environ['WO']);S=Path(os.environ['SW_OUT'])
paths={a['id']:Path(a['locations'][0]['path']) for a in json.load(open(L/'assets.json'))['assets']}
maps={'full':list(range(1,10)),'base':[1,2,4,7],'l5':[1,4,5,7],'l8':[1,4,7,8]}
extra={'base':2,'l5':5,'l8':8}
def load(arm,step):
    path=paths['read8_v7_base_061036' if step==61036 else f'wm_{arm}_{step}']
    z=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    cfg=z['config'];c=cfg['model'].copy();src=path.parent.parent/'src'
    assert z['step']==step and list(z['arms'])==[arm] and c['seed']==42 and c['d_model']==384
    assert c['kv_refresh_loops']==maps[arm] and c['stride']==1 and c['swa_window']==256
    assert c['body_layer_map']==[0,0,0,1,1,1,2,2,2] and cfg['effective_tokens_per_update']==130944
    assert cfg['data_sha256']['train.bin']=='e27619468cdd12411821b49b1c57caea03deb4ebfa7b1b78c835e518c911a5ed'
    for f in ['v7_arch.py','train_d3_v6_ceiling.py','train_qwen3_vs_loop.py']:
        assert hashed(src/f)==cfg['source_sha256'][f]
    c.update(l0_scale_max=1.6,body_scale_max=2.4)
    n=build_model('v6',c)
    n.load_state_dict(z['arms'][arm],strict=True)
    n=n.cuda().eval().requires_grad_(False)
    assert n.ref_set==set(maps[arm]) and n.h==8 and n.hkv==4 and n.head.weight is n.emb.weight
    n.stride=1;n.narrow=n.order=n.rank=n.aux_ntp=0
    n._get_block_mask=lambda t,w,d:causal_mask(t,d,w)
    # Independent traversal using the archived training forward, equal FP32 primitives.
    raw=(src/'v7_arch.py').read_text()
    f,=[a for a in ast.walk(ast.parse(raw)) if isinstance(a,ast.FunctionDef) and a.name=='forward']
    code=ast.get_source_segment(raw,f).replace('f, _ = self.ffn(','f = self.ffn(')
    code=code.replace('logits = self.head(self.nf(x))','return x')
    ctx=dict(torch=torch,F=F,_flex_attn_compiled=flex,unit_rms=unit_rms,_softcap_12=True)
    exec(code,ctx)
    print('loaded',arm,step,path,flush=True)
    return n,ctx['forward']
def data(tag):
    z=np.load((O if tag=='fresh' else S)/(tag+'.npz'))['ids']
    assert z.shape==({'fresh':256,'main':384,'pilot':8}[tag],129)
    return gpu(z)
class Replay(Panel):
    def __init__(self,n,x):
        self.n=n;self.x=x;self.t=T=x.shape[1]
        self.c=n.cos[:,:,:T];self.s=n.sin[:,:,:T]
        self.m=[causal_mask(T,x.device,n.swa_window if t in n.swa_loops else None) for t in range(10)]
        assert all(torch.equal(m,self.m[0]) for m in self.m)
        self.snap={};self.u={};self.q={};self.mem={};self.g={};self.v={}
        self.true=self.suffix()
        assert list(self.v)==[0,*sorted(n.ref_set)]
    def kv(self,t,u):
        n=self.n;j=n.body_layer_map[t-1] if t else -1
        return n._proj_kv(u,self.c,self.s,n.body_wk[j] if t else n.attn0_wk,n.body_wv[j] if t else n.attn0_wv,t,j)
    def suffix(self,mods=None):
        n=self.n
        if mods:
            start=min(mods);x,s,vs,k,f=self.snap[start];s=list(s);vs=list(vs)
        else:
            start=0;x=n.emb(self.x);s=[unit_rms(x)];vs=[];k=f=None
        for t in range(start,10):
            if not mods:self.snap[t]=(x,s.copy(),vs.copy(),k,f)
            j=n.body_layer_map[t-1] if t else -1
            z=x if not t else x+n.tokmix_alpha_attn[t]*n.tok_mixer_attn(t,s)
            u=n.n1[t](z);q=n._proj_q(u,self.c,self.s,n.body_wq[j] if t else n.attn0_wq,t,j)
            if t==0 or t in n.ref_set:
                k,v=self.kv(t,u);vs.append(v)
                if t:
                    w=n.slot_gates[len(vs)-2](u).unflatten(-1,(4,len(vs))).softmax(-1).transpose(1,2)
                    f=sum(w[...,i:i+1]*val for i,val in enumerate(vs))
                    if not mods:self.g[t]=w[...,-1:]
                else:f=v
                if not mods:self.v[t]=v
            if not mods:self.u[t]=u;self.q[t]=q;self.mem[t]=(k,f)
            kk,ff=mods[t] if mods and t in mods else (k,f)
            if mods and t==start:assert torch.equal(q,self.q[t])
            values=torch.cat((vs[0],ff),-1) if t else vs[0]
            y=(native_sdpa if t else softcap_sdpa)(q,kk,values,self.m[t])
            x=x+self.project(t,u,y)
            z=x if not t else x+n.tokmix_alpha_ffn[t]*n.tok_mixer_ffn(t,s)
            x=x+n.ffn(n.n2[t](z),t,n.shared_stage_map[t])
            s.append(unit_rms(x))
        return x
    def changes(self,t):
        k,f=self.mem[t];ko,fo=self.mem[t-1];g=self.g[t];v=self.v[t]
        d=g*(v-fo)
        yield 'K',{t:(ko,f)}
        yield 'F',{t:(k,fo)}
        yield 'KF',{t:(ko,fo)}
        yield 'insert',{t:(k,fo+d)}
        yield 'reweight',{t:(k,f-d)}
        if t in (4,7):
            for label,r,p in [('oldU',t-1,t),('oldP',t,t-1),('oldUP',t-1,t-1)]:
                key,val=self.kv(p,self.u[r])
                yield label,{t:(key,f+g*(val-v))}
        if t in (3,6,9):
            ka,fa=self.mem[t-2]
            yield 'firstK',{t:(ka,f)}
            yield 'firstF',{t:(k,fa)}
            yield 'firstKF',{t:(ka,fa)}
            yield 'both',{t-1:(ka,fa),t:(ka,fa)}
    def trace(self,t,donor):
        k,f=self.mem[t];ko,fo=self.mem[t-1];q=self.q[t][:,:,-32:];m=self.m[t][-32:]
        u=self.u[t][:,-32:];v0=self.v[0]
        dg=lambda a,b:torch.cat((a,b),-1)
        def diag(q):
            sc=q@rep(k).transpose(-1,-2)/math.sqrt(128)
            alt=q@rep(ko).transpose(-1,-2)/math.sqrt(128)
            z=(alt-sc)*m;z=(z-z.sum(-1,keepdim=True)/m.sum(-1,keepdim=True))*m
            a=sc.masked_fill(~m,-torch.inf).softmax(-1);b=alt.masked_fill(~m,-torch.inf).softmax(-1)
            return (z.square().sum(-1)/m.sum(-1)).mean((1,2)).sqrt(),.5*(a-b).abs().sum(-1).mean((1,2)),a,b
        score,tv,a,b=diag(q)
        v=rep(dg(v0,f));vo=rep(dg(v0,fo))
        base=a@v;ok=b@v;of=a@vo;both=b@vo
        ref=self.project(t,u,base)
        dq=donor[torch.arange(len(q),device=q.device)%len(donor)]
        dq=dq*(q.norm(dim=-1,keepdim=True)/dq.norm(dim=-1,keepdim=True).clamp_min(1e-10))
        ds,dt,da,db=diag(dq)
        return dict(k=rel(ko,k),f=rel(fo,f),score=score,tv=tv,readK=rel(ok,base),readF=rel(of,base),readKF=rel(both,base),
            outK=rel(self.project(t,u,ok),ref),outF=rel(self.project(t,u,of),ref),outKF=rel(self.project(t,u,both),ref),
            qAltScore=ds,qAltTV=dt,absF=rms(a@rep(f-fo)),qAltF=rms(da@rep(f-fo)),share=self.g[t].mean((1,2,3)))
def basis(k):
    kc=k.double()
    return torch.linalg.eigh(kc.transpose(-1,-2)@kc)[1][...,-8:]
def batch(n,fn,seq,arm,step,donor,verify):
    x=seq[:,:128];y=seq[:,97:]
    assert y.shape[1]==32 and torch.equal(x[:,-31:],y[:,:-1])
    p=Replay(n,x)
    layers=list(range(1,10)) if arm=='full' else ([2,4,7] if step==61036 else [extra[arm]])
    def lp(h):return n.head(n.nf(h[:,-32:])).log_softmax(-1)
    def loss(z):return -z.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    ref=lp(p.true);base=loss(ref);prob=ref.exp()
    if verify:
        orig=fn(n,x);e=(base-loss(lp(orig))).abs().mean().item()
        assert e<1e-4 and (orig-p.true).abs().max()<1e-4
        assert torch.equal(p.suffix({layers[0]:p.mem[layers[0]]}),p.true)
        assert not p.m[0].triu(1).any()
        if len(seq)==8:
            x2=x.clone();x2[:,-8:]=1
            pair=torch.cat((x,x2))
            for joint in (Replay(n,pair).true,fn(n,pair)):
                left,right=joint.chunk(2)
                assert (left[:,:-8]-right[:,:-8]).abs().max()<1e-4
            print('pilot replay',e,flush=True)
    r={'ref':base,'targets':y};Q={t:p.q[t][:,:,-32:].clone() for t in layers} if donor is None else donor
    eig={}
    for t in layers:
        if donor is not None:
            for ii in [t-1,t]:
                if ii not in eig:eig[ii]=basis(p.mem[ii][0])
            ov=(eig[t-1].transpose(-1,-2)@eig[t]).square().sum((-1,-2)).mean(1)/8
            r[f'{t}_overlap']=ov
            for label,val in p.trace(t,Q[t]).items():r[f'{t}_'+label]=val
        for name,mods in p.changes(t):
            alt=lp(p.suffix(mods))
            r[f'{t}_dn_'+name]=loss(alt)-base
            r[f'{t}_kl_'+name]=(prob*(ref-alt)).sum(-1)
    return npdict(r),Q
@torch.no_grad()
def run(case):
    arm,step=case.split('-');step=int(step);n,fn=load(arm,step)
    t0=time.monotonic()
    _,donor=batch(n,fn,data('pilot'),arm,step,None,True)
    if os.getenv('PILOT'):return
    for tag in ['main','fresh']:
        dst=O/f'{case}_{tag}.npz'
        if dst.exists():raise RuntimeError(str(dst))
        seq=data(tag);rows=[]
        bs=32 if arm=="full" or step==61036 else 96
        for i in range(0,len(seq),bs):
            z,_=batch(n,fn,seq[i:i+bs],arm,step,donor,i==0)
            rows.append(z)
            if i%128==0:print(case,tag,i,round(time.monotonic()-t0,1),round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        merge(dst,rows)
        print('saved',dst.name,hashed(dst),flush=True)
if __name__=='__main__':
    setup(122305)
    free,total=torch.cuda.mem_get_info();assert free>total*.70
    torch.cuda.set_per_process_memory_fraction(min(.45,18*2**30/total))
    for case in sys.argv[1:]:
        run(case);gc.collect();torch.cuda.empty_cache()
