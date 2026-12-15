"""Replay the old 4x64 packing. Change a single site's write, recomputing the last MLP and vocab."""
import math,time
import numpy as np
import torch
from torch.nn import functional as F
import attention_inputs as native
from safetensors import safe_open

@torch.inference_mode()
def work(root,out,rank,stage):
    start=time.monotonic()
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    config,layers,rope,embed=native.assemble('qwen35',23)
    last=layers[23]
    assert len(layers)==config.num_hidden_layers==24 and config.tie_word_embeddings
    norm=Qwen3_5RMSNorm(config.hidden_size,eps=config.rms_norm_eps)
    with safe_open(next(native.MODEL35.glob('*.safetensors')),framework='pt') as f:
        norm.load_state_dict({'weight':f.get_tensor('model.language_model.norm.weight').cuda()},assign=True)
    I=root/'inputs'
    old=np.load(I/'pca_bases.npz')
    counts=old['fit_counts']
    op=lambda k:torch.as_tensor(old[k+'_23_attention_out'],dtype=torch.float32,device='cuda')
    mu,b,sd=op('mu'),op('basis')[:,:2].contiguous(),op('values')[:2].sqrt()
    u=torch.tensor(np.random.default_rng(121515).standard_normal(2048),device='cuda',dtype=torch.float32)
    u=F.normalize(u-b@(b.T@u),dim=0)
    rng=np.random.default_rng(120812)
    rng.permutation(32768)
    cache={}
    last.register_forward_pre_hook(lambda m,args:cache.update(res=args[0]))
    last.self_attn.register_forward_hook(lambda m,args,res:cache.update(attn=res[0]))
    last.self_attn.o_proj.register_forward_hook(lambda m,args,res:cache.update(oin=args[0],proj=res))
    causal=torch.full((260,260),-float('inf'),dtype=embed.dtype,device='cuda').triu(1)[None,None]
    interventions=[]
    pack_count,tested,mis=0,0,0.
    def replay(x):
        return x+last.mlp(last.post_attention_layernorm(x))
    def score(h,y):
        h=norm(h)
        dest=[]
        for hs,ys in zip(h.split(192),y.split(192)):
            logits=F.linear(hs,embed).float()
            nll=F.cross_entropy(logits,ys,reduction='none')
            mx,idx=logits.max(1)
            logp=mx-torch.logsumexp(logits,dim=1)
            dest.append(torch.stack([nll,idx.float(),logp],dim=1))
        return torch.cat(dest,0)
    for split in ['fresh','replicate']:
        src=np.load(I/f'input_{split}.npz')
        order=rng.permutation(len(src['docs'])).reshape(-1,4)
        index=np.array_split(np.arange(len(order)),4)[rank]
        if stage=='pcmini':index=index[:8]
        doc=src['docs'][order[index]]
        ids=src['qwen35'][order[index],:64].astype(np.int32)
        packed=np.concatenate([ids,np.full((*ids.shape[:2],1),config.eos_token_id,dtype=np.int32)],axis=-1).reshape(-1,260)
        scores,oin=[],[]
        print(split,rank,len(index),round(time.monotonic()-start,2))
        for step in range(0,len(index),16):
            a=torch.tensor(packed[step:step+16],device='cuda',dtype=torch.long)
            hidden=embed[a]
            pos=torch.arange(260,device='cuda').expand(len(a),-1)
            rot=rope(hidden,pos[None].expand(3,-1,-1))
            for i,layer in enumerate(layers):
                hidden=layer(hidden,position_embeddings=rot,position_ids=pos,
                        attention_mask=causal if layer.layer_type=='full_attention' else None)
            assert torch.equal(cache['attn'],cache['proj'])
            raw=cache['attn'].float()
            s=(raw-mu)@b
            z=s/sd
            scores.append(z.reshape(len(a),4,65,2)[:,:,:64].cpu().numpy())
            oin.append(cache['oin'].float().norm(dim=-1).reshape(len(a),4,65)[:,:,:64].cpu().numpy())
            choose=np.where(index[step:step+len(a)]%16==0)[0]
            if len(choose):
                assert len(choose)==1
                row=int(choose[0])
                mask=torch.arange(260,device='cuda')%65<63
                r=cache['res'][row][mask]
                w=raw[row][mask]
                y=a[row].roll(-1,0)[mask]
                actual=hidden[row][mask]
                base=replay(r+w.to(r.dtype))
                if tested==0:
                    # Match the exact shape of the original fused kernels for the identity check.
                    full=replay(cache['res']+cache['attn'])
                    assert torch.equal(hidden,full),float((hidden-full).abs().max())
                mis=max(mis,float(((base.float()-actual.float()).norm()/actual.float().norm()).item()))
                read=[score(base,y)]
                for i in [0,1]:
                    comp=s[row][mask,i,None]
                    for direction in [-b[:,i],u,-u]:
                        pert=w+comp*direction
                        read.append(score(replay(r+pert.to(r.dtype)),y))
                data=torch.stack(read,dim=1).cpu().numpy()
                assert np.isfinite(data).all()
                interventions.append((int(split=='replicate'),index[step+row],data))
                tested+=len(y)
            pack_count+=len(a)
            if step%192==0:print('progress',rank,pack_count,tested,round(time.monotonic()-start,2))
        result=np.concatenate(scores)
        assert np.isfinite(result).all()
        np.savez(out/f'{split}{rank}.npz',idx=index,doc=doc,ids=ids,z=result,oin=np.concatenate(oin))
    np.savez(out/f'effects{rank}.npz',split=np.array([x[0] for x in interventions]),idx=np.array([x[1] for x in interventions]),
             data=np.stack([x[2] for x in interventions]))
    return dict(docs=4*pack_count,positions=256*pack_count,n_intervened=tested,orig_full_equal=True,
                small_chunk_replay_relative_error=mis,base_ce=float(np.concatenate([x[2][:,0,0] for x in interventions]).mean()))
