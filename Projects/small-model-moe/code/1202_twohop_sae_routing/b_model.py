"""Frozen text-model reads, per-head native OV decomposition, official residual SAE."""
import os,sys
from pathlib import Path
from collections import defaultdict
from contextlib import ExitStack
import numpy as np
import torch
from torch.nn import functional as F
from b_panels import HERE,QD,MODEL35

for name in ('round1_long_range','round2_causal_circuit','1201_spectral_training'):
    sys.path.insert(0,str(HERE.parent/name))
from frozen import Replay
import proof_cases,run_frozen_panel
proof_cases.BASE['qwen35']=MODEL35
run_frozen_panel.BASE['qwen35']=MODEL35
from reasoning_probes import batch

def value(out):return out[0] if isinstance(out,tuple) else out
def select(z,lens):return z[torch.arange(len(lens),device=z.device),lens-1]
def random_orthogonal(vec,seed):
    g=torch.Generator(device=vec.device).manual_seed(seed)
    noise=torch.randn(vec.shape,device=vec.device,generator=g)
    noise-=vec*(vec*noise).sum(-1,keepdim=True)/vec.square().sum(-1,keepdim=True).clamp_min(1e-12)
    return noise*(vec.norm(dim=-1,keepdim=True)/noise.norm(dim=-1,keepdim=True).clamp_min(1e-12))
class Reader:
    def __init__(self,name):
        self.r=Replay(name); self.name=name
        self.layers=(12,15) if self.r.gated else (13,)
        self.full=self.layers[-1];self.red=None;self.sae={}
        self.device=next(self.r.decoder.parameters()).device
        self.head=self.r.model.lm_head.weight.detach().float()
    def residual_encoding(self,layer,x):
        if layer not in self.sae:
            self.sae[layer]={k:v.to(self.device) for k,v in torch.load(QD/f'layer{layer}.sae.pt',map_location='cpu',weights_only=True).items()}
        w=self.sae[layer]; scores=F.linear(x.float(),w['W_enc'],w['b_enc'])
        vals,ids=scores.topk(50);z=torch.zeros_like(scores).scatter_(-1,ids,vals)
        recon=F.linear(z,w['W_dec'],w['b_dec']);return z,recon
    def spectral_tail(self,raw):
        mod=self.r.modules[self.full];d=mod.head_dim
        if self.red is None:
            # W_O,h W_V,h = Q_o (R_o R_v^T) Q_v^T. Its left singular vectors
            # span writes. The Qwen3.5 query-dependent value gate is already
            # present in native pre-W_O raw. Apply the output-space projection
            # to that actual write, then sum across heads.
            O=mod.o_proj.weight.float();V=mod.v_proj.weight.float();red=[]
            for h in range(self.r.heads[self.full]):
                vi=h//mod.num_key_value_groups
                oh=O[:,h*d:(h+1)*d];vh=V[vi*d:(vi+1)*d,:]
                q,r=torch.linalg.qr(oh,mode='reduced');_,s=torch.linalg.qr(vh.T,mode='reduced')
                u,_,_=torch.linalg.svd(r@s.T,full_matrices=False);high=q@u[:,:int(np.ceil(.3*d))]
                red.append(oh-high@(high.T@oh))
            self.red=torch.stack(red)
        return torch.einsum('bhd,hod->bo',raw.float().view(len(raw),-1,d),self.red)
    def score(self,seq,opt,stats=False,patch=None):
        ids,lens=batch(seq,self.device); capture={};full=self.full
        with ExitStack() as st:
            def hook(handle):st.callback(handle.remove)
            if stats:
                for l in self.layers:
                    def res(_,a,o,l=l):capture[('res',l)]=value(o).detach()
                    hook(self.r.decoder.layers[l].register_forward_hook(res))
                mod=self.r.modules[full]
                def before(_,a,kw):
                    capture['input']=kw['hidden_states'];capture['rope']=kw['position_embeddings']
                def pre_output(_,a):capture['pre_o']=select(a[0],lens)
                hook(mod.register_forward_pre_hook(before,with_kwargs=True))
                hook(mod.o_proj.register_forward_pre_hook(pre_output))
                if self.r.gated:
                    def mixer(_,a,o):capture[('write',12)]=select(value(o),lens).float()
                    hook(self.r.decoder.layers[12].linear_attn.register_forward_hook(mixer))
            if patch:
                layer,delta=patch
                mod=self.r.modules[layer] if layer in self.r.modules else self.r.decoder.layers[layer].linear_attn
                def edit(_,args,o):
                    x=value(o).clone();at=torch.arange(len(lens),device=x.device)
                    x[at,lens-1]=(x[at,lens-1].float()+delta).to(x.dtype)
                    return (x,*o[1:]) if isinstance(o,tuple) else x
                hook(mod.register_forward_hook(edit))
            state=select(self.r.decoder(input_ids=ids,use_cache=False).last_hidden_state,lens)
        opts=torch.as_tensor(opt,device=self.device)
        # Full-vocabulary FP32 final head, four/two choices indexed only afterwards.
        logits=F.linear(state.float(),self.head.float()); pair=logits.gather(1,opts)
        scores=(pair[:,0]-pair[:,1]).cpu().tolist()
        if not stats:return scores
        x=capture.pop('input');rope=capture.pop('rope');mod=self.r.modules[full];d=mod.head_dim
        q=mod.q_proj(x).reshape(*x.shape[:2],-1,d*(1+self.r.gated))[...,:d]
        k=mod.k_proj(x).reshape(*x.shape[:2],-1,d)
        q,k=self.r.rotate(mod.q_norm(q).transpose(1,2),mod.k_norm(k).transpose(1,2),*rope)
        qq=select(q.transpose(1,2),lens)
        raw=torch.einsum('bhd,bhtd->bht',qq.float(),k.repeat_interleave(mod.num_key_value_groups,1).float())*mod.scaling
        raw.masked_fill_(torch.arange(ids.shape[1],device=ids.device)[None,None,:]>=lens[:,None,None],-torch.inf)
        capture['native_mass']=raw.softmax(-1).cpu().numpy()
        capture['nonfirst_mass']=raw[:,:,1:].softmax(-1).cpu().numpy()
        capture[('write',full)]=self.spectral_tail(capture.pop('pre_o'))
        return scores,capture
