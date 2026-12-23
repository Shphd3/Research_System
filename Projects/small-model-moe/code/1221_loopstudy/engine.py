"""Frozen V6/V7 reference and exact suffix replay. Derived from ../1221_semantic/run.py."""
import ast, hashlib, os, time, sys
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from model import (build_model, native_sdpa, softcap_sdpa, causal_mask, unit_rms)
from v6score import load_net

R = Path('/data/250010109/MoE_Router/experiments')
# all output paths are supplied by callers
P = 0
CASES = ['base','full','unet2','nomix','latest','full30','latest30']
def flex(q,k,v,score_mod,block_mask,enable_gqa):
    return (native_sdpa if score_mod is None else softcap_sdpa)(q,k,v,block_mask)

def load(case,step):
    arm=case.removesuffix('30')
    v7=arm in ('base','nomix','unet2')
    code=R/('1220_nomix' if arm in ('nomix','latest') else '1220_pair')/'d384'
    path=code/'src/v7_arch.py'

    ck=(code if v7 else R/'1219_v6_long/reserved384c')/('run_'+arm)/f'weights_{step:06d}.pt'
    meta=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
    cfg=meta['config']
    assert cfg['model']['seed']==42 and cfg['effective_tokens_per_update']==130944 and cfg['data_sha256']['train.bin']=='e27619468cdd12411821b49b1c57caea03deb4ebfa7b1b78c835e518c911a5ed'
    assert list(meta['arms'])==[arm]
    if v7:
        obj=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
        cfg=dict(obj['config']['model'])
        assert obj['step']==step and list(obj['arms'])==[arm]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==obj['config']['source_sha256'][path.name]
        assert cfg['stride']==(2 if arm=='unet2' else 1)
        assert not any(cfg[k] for k in ('ngram','aux_ntp','kv_rank')) and cfg['residual']==384
        cfg.update(l0_scale_max=1.6,body_scale_max=2.4)
        net=build_model('latest' if arm=='nomix' else 'v6',cfg)
        net.load_state_dict(obj['arms'][arm],strict=True)
        net=net.cuda().eval()
    else:
        net=load_net(ck)
        assert net.checkpoint_step==step
    assert net.ref_set=={1,2,4,7 if v7 else 6} and net.swa_window==256
    net.stride=2 if arm=='unet2' else 1
    net.aux_ntp=net.rank=net.order=net.narrow=0
    net._get_block_mask=causal_mask_adapter=lambda n,w,d:causal_mask(n,d,w)
    # Extract the saved entry points only. Avoid importing the training stack.
    code_text=path.read_text()
    tree=ast.parse(code_text)
    def function(name):
        f,=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
        return ast.get_source_segment(code_text,f)
    env=dict(torch=torch,F=F,unit_rms=unit_rms,_flex_attn_compiled=flex,_softcap_12=True,P=P)
    exec(function('expand_completed'),env)
    body=function('forward')
    assert body.count('f, _ = self.ffn(')==1 and body.count('sources.append(unit_rms(x))')==1
    body=body.replace('f, _ = self.ffn(','f = self.ffn(')
    body=body.replace('sources.append(unit_rms(x))','''sources.append(unit_rms(x))
            if t == 0: track=[]
            pos=(last+1)//s-1 if 4<=t<7 else last
            track.append(x[torch.arange(B,device=x.device),pos])
            if t == 5:
                assert T == length // s
            if t == 7:
                assert T == length
                snap = (x[:,P:], [z[:,P:] for z in sources], k, values, y[:,:,P:])
            if t == 8:
                assert torch.equal(k,snap[2]) and torch.equal(values,snap[3])
                snap += (y[:,:,P:], x[:,P:])
            if t == 9:
                return snap + (x[:,P:],torch.stack(track,dim=1))''')
    exec(body,env)
    return net,env['forward']

import json
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(R/'1219_loop/hrj/gpt2-tokenizer.json'))
def setup(seed=122113):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
def start(case):
    arm,step=case.split('-')
    net,f=load(arm,int(step))
    assert not net.training and net.n_loops==10 and net.h==8 and net.hkv==4
    return net,f
def save(dest,values):
    dest=Path(dest)
    assert all(np.isfinite(v).all() for v in values.values() if np.asarray(v).dtype.kind in 'fiu')
    with open(dest.with_suffix('.part'),'wb') as f:np.savez(f,**values)
    os.replace(dest.with_suffix('.part'),dest)
def merge(dest,chunks):
    values={k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    save(dest,values)
    return values
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
def npdict(z):return {k:v.detach().cpu().numpy() for k,v in z.items()}
def cos(a,b):return F.cosine_similarity(a,b,dim=-1)
class Replay:
    """Positions idx: [N,Q]. Late blocks read fixed historical K,V. No late edits to KV."""
    def __init__(self,net,f,x,idx,verify=False):
        self.n=net
        if idx.ndim==1:idx=idx[:,None]
        self.idx=idx
        self.x=x
        nb,T=x.shape
        ii=torch.arange(nb,device=x.device)[:,None]
        self.i=ii
        f.__globals__['last']=idx[:,-1]
        queries={}
        raw=net._proj_q
        def select(a):return a[ii,idx]
        def selecth(a):return select(a.transpose(1,2)).transpose(1,2)
        def query(xn,c,s,w,t,j):
            q=raw(xn,c,s,w,t,j)
            if t in [7,8,9]:queries[t]=selecth(q)
            return q
        net._proj_q=query
        try:z,s,k,v,r7,r8,h8,h9,track=f(net,x)
        finally:net._proj_q=raw
        self.k,self.v=k,v
        self.track=track
        self.z,self.s,self.r7,self.r8,self.h8,self.h9=select(z),[select(a) for a in s],selecth(r7),selecth(r8),select(h8),select(h9)
        self.q=queries
        assert torch.equal(self.z[:,-1],track[:,7]) and torch.equal(self.h8[:,-1],track[:,8])
        self.c=net.cos[0,0,idx][:,None];self.sn=net.sin[0,0,idx][:,None]
        dist=idx[:,:,None]-torch.arange(T,device=x.device)
        self.m9=(dist>=0)[:,None]
        self.m8=((dist>=0)&(dist<net.swa_window))[:,None]
        self.xn=self.an(8,self.z,self.s)
        self.ar=self.project(8,self.xn,self.r8)
        self.ao=self.project(8,self.xn,self.r7)
        self.d=self.z+self.ar
        self.fo=self.z+self.ao
        self.moe=self.h8-self.d
        self.r9=self.h9-self.h8
        if verify:
            assert not torch.is_grad_enabled()
            assert T<=net.cfg['seq']
            q8=self.project_q(8,self.xn)
            assert (q8-self.q[8]).abs().mean()<1e-4
            read=native_sdpa(q8,self.k,self.v,self.m8)
            assert (read-self.r8).abs().mean()<1e-4
            state=self.z+self.project(8,self.xn,read)
            new=state+self.ffn(8,state,self.s)
            check=self.finish(new)
            for a,b in [(new,self.h8),(check,self.h9)]:
                assert (a-b).abs().mean()<1e-4,(a-b).abs().mean()
            self.err=(self.logits(check)-self.logits(self.h9)).abs().mean().item()
            assert self.err<.001,self.err
    def an(self,t,h,s):
        n=self.n
        return n.n1[t](h+n.tokmix_alpha_attn[t]*n.tok_mixer_attn(t,s))
    def project_q(self,t,xn):
        n=self.n
        j=n.body_layer_map[t-1]
        return n._proj_q(xn,self.c,self.sn,n.body_wq[j],t,j)
    def project(self,t,xn,r):
        n=self.n
        j=n.body_layer_map[t-1]
        g=n.q_gates[t-1](xn).sigmoid().transpose(1,2).unsqueeze(-1)
        a,b=r.chunk(2,-1)
        flat=lambda y:y.transpose(1,2).flatten(2)
        return n.body_wo[j](flat(g*n.yn_raw(a))*n.raw_scale[t-1]+flat((1-g)*n.yn_src(b))*n.og_body[j](xn))
    def xf(self,t,h,s):
        n=self.n
        return n.n2[t](h+n.tokmix_alpha_ffn[t]*n.tok_mixer_ffn(t,s))
    def ffn(self,t,h,s):
        return self.n.ffn(self.xf(t,h,s),t,self.n.shared_stage_map[t])
    def shared(self,t,h,s):
        x=self.xf(t,h,s)
        n=self.n.ffn;j=self.n.shared_stage_map[t]
        return n.sh_w2_list[j](F.silu(n.sh_w1_list[j](x))*n.sh_w3_list[j](x))*torch.sigmoid(n.sh_gate[t](x))
    def stage9(self,h):
        src=self.s+[unit_rms(h)]
        xn=self.an(9,h,src)
        q=self.project_q(9,xn)
        read=native_sdpa(q,self.k,self.v,self.m9)
        return h+self.project(9,xn,read),src
    def finish(self,h):
        y,s=self.stage9(h)
        return y+self.ffn(9,y,s)
    def after_read(self,r):
        y=self.z+self.project(8,self.xn,r)
        return y+self.ffn(8,y,self.s)
    def states(self):
        return {'A':self.h8,'B':self.fo+self.ffn(8,self.fo,self.s),'D':self.d,'F':self.fo,'E':self.z}
    def finish_many(self,hs,block=6):
        # One call per MoE instead of one per counterfactual. Each independent at these late steps.
        keys=list(hs)
        out={}
        for start in range(0,len(keys),block):
            kk=keys[start:start+block]
            ys=[];last=[]
            for k in kk:
                y,s=self.stage9(hs[k]);ys.append(y);last.append(s[-1])
            n=len(ys);y=torch.cat(ys)
            s=[v.repeat(n,1,1) for v in self.s]+[torch.cat(last)]
            updated=y+self.ffn(9,y,s)
            out.update(zip(kk,updated.chunk(n,0)))
        return out
    def logits(self,h):return self.n.head(self.n.nf(h))
def from_part(net,f,part,check=False):
    inp=[gpu(r['ids']) for r in part]
    x=torch.nn.utils.rnn.pad_sequence(inp,batch_first=True)
    return Replay(net,f,x,gpu([len(a)-1 for a in inp]),check)
