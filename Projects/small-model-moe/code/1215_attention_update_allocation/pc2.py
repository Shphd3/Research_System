"""Exact-shaped last block, FP32 downstream, held-out mean substitution, two extra symmetric controls."""
import math,time,copy
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
import attention_inputs as native

@torch.inference_mode()
def work(root,out,rank,stage):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    t=time.monotonic()
    I=root/'inputs'
    d=np.load(I/'pc2_probe.npz')
    u0=np.load(I/'pca_bases.npz')
    config,layers,rope,embed=native.assemble('qwen35',23)
    last=layers[-1]
    norm=Qwen3_5RMSNorm(config.hidden_size,eps=config.rms_norm_eps)
    with safe_open(next(native.MODEL35.glob('*.safetensors')),framework='pt') as fh:
        norm.load_state_dict({'weight':fh.get_tensor('model.language_model.norm.weight').cuda()},assign=True)
    e32=embed.float()
    norm=norm.float()
    mlp=copy.deepcopy(last.mlp).float()
    pre=copy.deepcopy(last.post_attention_layernorm).float()
    as32=lambda x:torch.tensor(x,dtype=torch.float32,device='cuda')
    mean=as32(u0['mu_23_attention_out'])
    b=as32(u0['basis_23_attention_out'][:,:2])
    sd=as32(u0['values_23_attention_out'][:2]).sqrt()
    cond=as32(d['mu'])*sd
    flags=as32(d['flags'][:,1])
    rand=as32(np.random.default_rng(12082026).standard_normal((2048,2)))
    u=torch.linalg.qr(rand-b@(b.T@rand)).Q
    cache={}
    last.register_forward_pre_hook(lambda m,args:cache.update(res=args[0]))
    last.self_attn.register_forward_hook(lambda m,args,res:cache.update(attn=res[0]))
    def score(h,y,letters=True):
        h=norm(h)
        vals=[]
        for hs,ys in zip(h.split(256),y.split(256)):
            logits=F.linear(hs,e32)
            p=logits.softmax(1)
            v=F.cross_entropy(logits,ys,reduction='none')
            vals.append(torch.stack([v,p@flags,logits.argmax(1).float(),p.max(1).values],dim=-1))
        return torch.cat(vals)
    def run_frames(ids):
        a=torch.tensor(np.concatenate([ids,np.full((*ids.shape[:2],1),config.eos_token_id)],axis=-1).reshape(-1,260),device='cuda',dtype=torch.long)
        h=embed[a]
        pos=torch.arange(260,device='cuda').expand(len(a),-1)
        rotary=rope(h,pos[None].expand(3,-1,-1))
        mask=torch.full((260,260),-float('inf'),dtype=embed.dtype,device='cuda').triu(1)[None,None]
        for layer in layers:
            h=layer(h,position_embeddings=rotary,position_ids=pos,attention_mask=mask if layer.layer_type=='full_attention' else None)
        r=cache['res']
        w=cache['attn']
        def replaybf(z):
            x=r+z.bfloat16()
            return x+last.mlp(last.post_attention_layernorm(x))
        assert torch.equal(h,replaybf(w))
        def replay(new):
            x=r.float()+new
            return x+mlp(pre(x))
        raw=w.float()
        s=(raw-mean)@b
        ref=cond[a]
        maskpos=(torch.arange(260,device='cuda')%65)<63
        take=lambda x:x[:,maskpos].reshape(-1,x.shape[-1])
        y=a.roll(-1,1)[:,maskpos].flatten()
        results=[score(take(replay(raw)),y),score(take(h).float(),y)]
        for i in (0,1):
            c=s[:,:,i,None]
            mu=ref[:,:,i,None]
            change=c*b[:,i]
            avg=(c-mu)*b[:,i]
            for q in [raw-change,raw-avg,raw-2*avg,raw-u[:,0]*c,raw+u[:,0]*c,raw-u[:,1]*c,raw+u[:,1]*c]:
                results.append(score(take(replay(q)),y))
            results.append(score(take(replaybf(raw-change)).float(),y))
        return torch.stack(results,1).cpu().numpy().reshape(len(a),4,63,-1,4),s.cpu().numpy().reshape(len(a),4,65,2)[:,:,:64,:]/sd.cpu().numpy()
    selection=np.arange(rank*256,(rank+1)*256,4)
    all_res,all_z=[],[]
    for beg in range(0,len(selection),4):
        ix=selection[beg:beg+4]
        a,z=run_frames(d['ids'][ix])
        all_res.append(a)
        all_z.append(z)
        if beg%16==0: print(rank,beg,'seconds',time.monotonic()-t)
    data,z=np.concatenate(all_res),np.concatenate(all_z)
    assert np.isfinite(data).all()
    np.savez(out/f'swap{rank}.npz',idx=selection,data=data,z=z)
    # Exact illustrative documents selected by token type and relative position before the perturbation.
    pairs=[(72361,23),(17997,23),(42369,34),(22065,26),(16183,None),(33975,None)]
    examples=[]
    for f in sorted((root/'pc-r1').glob('fresh*.npz'))+sorted((root/'pc-r1').glob('replicate*.npz')):
        r=np.load(f)
        ids,docs=r['ids'],r['doc']
        for doc,loc in pairs:
            rr=np.argwhere(docs==doc)
            if not len(rr):continue
            i,j=rr[0]
            if loc is None:loc=int(np.argmax(np.abs(r['z'][i,j,:63,1])))
            examples.append((doc,int(j),loc,ids[i]))
    assert len(examples)==len(pairs)
    if rank==0:
        xx,zz=run_frames(np.stack([r[3] for r in examples]))
        np.savez(out/'examples.npz',doc=np.array([r[0]for r in examples]),pos=np.array([r[2]for r in examples]),
            ids=np.stack([r[-1][r[1]]for r in examples]),data=np.stack([xx[i,r[1],r[2]]for i,r in enumerate(examples)]),
            z=np.stack([zz[i,r[1],r[2]]for i,r in enumerate(examples)]))
    return dict(controls=2,positions=64*4*63,original_unchanged=True,loss=float(data[:,:,:,0,0].mean()),
                corr=float(np.corrcoef(z.flatten(),d['z'][selection].flatten())[0,1]))
