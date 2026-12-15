"""Paired forward replays for single-token branches and archived full candidate sequences."""
from collections import defaultdict
import math
import numpy as np
import torch
from data import OLD, OUT, content
from spectra import Circuit
from frozen import Replay
def value(out): return out[0] if isinstance(out,tuple) else out
def replace(out,x):return (x,*out[1:]) if isinstance(out,tuple) else x
def headsets(replay,family):
    rows=[r for r in content(OLD/'head_assignments.jsonl') if r['model']==replay.name]
    row=next((r for r in rows if r['family']==family),None)
    heads=(row['crossfit_heads'] if row else rows[0]['full_rank_heads'])
    return heads, (row['same_layer_control'] if row else controls(replay,heads))
def controls(replay,heads):
    rng=np.random.default_rng(12413)
    groups=defaultdict(list)
    for l,h in heads:groups[l].append(h)
    result=[]
    for l,group in sorted(groups.items()):
        choices=[h for h in range(replay.heads[l]) if h not in group]
        if len(choices)<len(group):
            # Full layer selected: sample same-size distinct set with the minimum unavoidable overlap.
            keep=choices+rng.choice(group,len(group)-len(choices),replace=False).tolist()
        else: keep=rng.choice(choices,len(group),replace=False).tolist()
        result.extend([[l,int(h)] for h in keep])
    return result
def random_delta(x,seed):
    gen=torch.Generator(device=x.device).manual_seed(seed)
    perm=torch.randperm(x.shape[-1],device=x.device,generator=gen)
    signs=torch.randint(0,2,(x.shape[-1],),generator=gen,device=x.device)*2.-1
    v=x[...,perm]*signs
    v-=x*((v*x).sum(-1,keepdim=True)/x.square().sum(-1,keepdim=True).clamp_min(1e-20))
    return v*(x.norm(dim=-1,keepdim=True)/v.norm(dim=-1,keepdim=True).clamp_min(1e-20))
class Engine:
    def __init__(self,name):
        self.r=Replay(name);self.circuit=Circuit(self.r)
        self.layers=list(self.r.decoder.layers)
        self.mods={}
        for i,layer in enumerate(self.layers):
            self.mods[i,'attention']=layer.self_attn if i in self.r.modules else layer.linear_attn
            self.mods[i,'mlp']=layer.mlp
    def setup(self,c):
        self.c=c;self.old='audit' not in c
        if self.old:
            ids,pos,_,div,aligned=self.r.prepare(c)
            if not aligned:raise ValueError(c['id'])
            self.ids=ids[:2].flatten(0,1);self.positions=[p for g in pos[:2] for p in g];self.query=div-1
            self.tokens=ids[0,:,div].tolist()
        else:
            self.ids=torch.tensor([self.r.encode(c[k]).ids for k in ('orig','flip_premise')],device='cuda')
            self.query=self.ids.shape[1]-1;self.tokens=c['audit'][self.r.name]['answer_ids']
        self.n=len(self.ids);half=self.n//2;self.swap=list(range(half,self.n))+list(range(half))
        self.hcap={};self.cap={};self.res={};self.before={}
        hooks=[]
        for i,layer in enumerate(self.layers):
            if i in self.r.modules:
                hooks.append(self.r.modules[i].o_proj.register_forward_pre_hook(lambda m,a,i=i:self.hcap.__setitem__(i,a[0][:self.n].detach())))
            for key in ('attention','mlp'):
                hooks.append(self.mods[i,key].register_forward_hook(lambda m,a,o,i=i,k=key:self.cap.__setitem__((i,k),value(o)[:self.n].detach())))
            hooks.append(layer.register_forward_hook(lambda m,a,o,i=i:self.res.__setitem__(i,value(o)[:self.n,self.query].detach())))
            hooks.append(layer.register_forward_pre_hook(lambda m,a,i=i:self.before.__setitem__(i,a[0][:self.n,self.query].detach())))
        try:self.base=self.score(getattr(self,'matched_batch',1))[:2]
        finally:
            for h in hooks:h.remove()
    def score(self,njobs):
        gold=self.c['gold']
        ids=self.ids.repeat(njobs,1)
        if self.old:return self.r.evaluate(ids,self.positions,torch.arange(self.n).repeat(njobs),None,gold)
        hidden=self.r.decoder(input_ids=ids,use_cache=False).last_hidden_state[:,-1]
        # Identical BF16 logits to full lm_head at both decision tokens.
        opts=self.r.model.lm_head.weight[self.tokens]
        if getattr(self,'fp32',False):return (hidden.float()@(opts[gold].float()-opts[1-gold].float())).tolist()
        logits=torch.nn.functional.linear(hidden,opts).float()
        return (logits[:,gold]-logits[:,1-gold]).tolist()
    def trace(self):
        norm=self.r.decoder.norm
        gold=self.c['gold']
        w=self.r.model.lm_head.weight[self.tokens[gold]].float()-self.r.model.lm_head.weight[self.tokens[1-gold]].float()
        last=self.res[len(self.layers)-1].float()
        eps=getattr(norm,'variance_epsilon',getattr(norm,'eps',1e-6))
        scale=(last.square().mean(-1,keepdim=True)+eps).rsqrt()
        gain=norm.weight.float()+int(self.r.gated)
        weights=gain*w*scale
        def dla(x):return (x.float()*weights).sum(-1)
        rows=[];vectors=[]
        for i in range(len(self.layers)):
            r=self.res[i]
            lens=(norm(r).float()*w).sum(-1)
            pre=(norm(self.before[i]).float()*w).sum(-1)
            a=self.cap[i,'attention'][:,self.query];m=self.cap[i,'mlp'][:,self.query]
            rows.append(dict(layer=i,kind='attention' if i in self.r.modules else 'linear_mixer',
                        lens=lens[::self.n//2].tolist(),pre=pre[::self.n//2].tolist(),attention=dla(a)[::self.n//2].tolist(),mlp=dla(m)[::self.n//2].tolist()))
            vectors.append(torch.stack([self.before[i][0],a[0],m[0]]))
        return rows,torch.stack(vectors).float().cpu().numpy().astype(np.float16)
    def runjobs(self,jobs,batch=12):
        results={}
        for start in range(0,len(jobs),batch):
            group=list(jobs[start:start+batch]); real=len(group)
            if getattr(self,'matched_batch',0):
                assert batch==self.matched_batch
                group += [(f'_padding{i}','heads',[]) for i in range(batch-len(group))]
            pre=defaultdict(list);post=defaultdict(list);hooks=[]
            for j,(tag,kind,choice) in enumerate(group):
                s=slice(j*self.n,(j+1)*self.n)
                if kind=='heads':
                    for l,h in choice:pre[l].append((s,h))
                elif kind in ('ov','ovrand'):
                    for l,h in choice:
                        d=self.r.modules[l].head_dim
                        raw=self.hcap[l][:,self.query,h*d:(h+1)*d].float()
                        _,wo,_,(v,rand)=self.circuit.bases(l,h)
                        diff=(raw[self.swap]-raw)@wo.T
                        rank=math.ceil(v.shape[1]*.3)
                        def proj(b):return (diff@b[:,:rank])@b[:,:rank].T
                        target=proj(v)
                        if kind=='ovrand':
                            z=proj(rand);target=z*(target.norm(dim=-1,keepdim=True)/z.norm(dim=-1,keepdim=True).clamp_min(1e-10))
                        post[l,'attention'].append((s,'add',target))
                elif kind in ('patch','random'):
                    l,k=choice;orig=self.cap[l,k];delta=orig[self.swap,1:].float()-orig[:,1:].float()
                    z=orig[self.swap,1:] if kind=='patch' else (orig[:,1:].float()+random_delta(delta,1011+l+100*(k=='mlp'))).to(orig.dtype)
                    post[l,k].append((s,'set',z))
                elif kind in ('rescue','sham'):
                    l,k,vec=choice
                    z=torch.as_tensor(vec,device='cuda',dtype=torch.float32).expand(self.n,-1)
                    if kind=='sham':z=random_delta(z,2101+int(l)+100*(k=='mlp'))
                    post[l,k].append((s,'add',z))
                else:raise KeyError(kind)
            for l,items in pre.items():
                mod=self.r.modules[l];donor=self.hcap[l][self.swap];d=mod.head_dim
                def ph(m,args,items=items,d=d,donor=donor):
                    x=args[0].clone()
                    for s,h in items:x[s,1:,h*d:(h+1)*d]=donor[:,1:,h*d:(h+1)*d]
                    return (x,)
                hooks.append(mod.o_proj.register_forward_pre_hook(ph))
            for key,items in post.items():
                def mh(m,args,out,items=items):
                    orig=value(out);x=orig.clone();adds={}
                    for s,kind,z in items:
                        if kind=='set':x[s,1:]=z
                        else:
                            if s.start in adds:adds[s.start][1]+=z
                            else:adds[s.start]=[s,z.clone()]
                    for s,z in adds.values():x[s,self.query]=(orig[s,self.query].float()+z).to(orig.dtype)
                    return replace(out,x)
                hooks.append(self.mods[key].register_forward_hook(mh))
            try:vals=self.score(len(group))
            finally:
                for h in hooks:h.remove()
            for j,(tag,*_) in enumerate(group[:real]):results[tag]=vals[2*j:2*j+2]
        return results
