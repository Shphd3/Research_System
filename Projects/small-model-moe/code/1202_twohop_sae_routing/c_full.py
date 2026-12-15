"""Use Track A's verified retrieval base and its own generated-first-hop/readout interface."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from a_model import LookupModel
from a_stage2 import stage2_ids
from c_common import HEAD, rms, rotate


class FullBase(nn.Module):
    def __init__(self,gate,seed):
        super().__init__()
        self.mode=gate['mode']
        self.raw=LookupModel.from_checkpoint(gate['checkpoints'][str(seed)])
        self.a1_state={k:v.detach().clone() for k,v in self.raw.updates['13'].state_dict().items()}
        self.tail=None

    def warm_adapter(self):return self.raw.updates['13']

    def restore_retrieval(self):
        self.warm_adapter().load_state_dict(self.a1_state)

    @torch.no_grad()
    def render(self,p):
        outputs=[]
        for start in range(0,len(p['labels']),64):
            batch={k:v[start:start+64] for k,v in p.items() if k!='choices'}
            ids,pos=stage2_ids(self.raw,batch,self.mode,self.raw.device,False)
            assert (pos==ids.size(1)-1).all()
            outputs.append(ids.cpu().numpy())
        new=dict(p,input_ids=np.concatenate(outputs))
        new['lengths']=np.full(len(outputs[0]) if len(outputs)==1 else len(p['labels']),new['input_ids'].shape[1],np.int32)
        return new

    def logits(self,ids,lengths,bank,routes,gate_weight=None):
        if not torch.all(lengths==ids.size(1)):raise ValueError('A2 readout expects unpadded inputs')
        hook=None
        if bank is not None:
            def hook(i, layer, x, rope, q, k, v, write):
                if i!=13:return write
                attn=layer.attn
                qraw=(attn.qkv(x[:,-1:])+self.raw.updates['13'](x[:,-1:]))[:,0,:q.shape[1]*HEAD]
                dq=torch.zeros_like(qraw)
                dv=x.new_zeros(len(x),x.size(1),v.size(1)*HEAD)
                for j,expert in enumerate(bank.entries):
                    where=torch.where(routes==j)[0]
                    if where.numel():
                        uq,uv=expert(x[where],lengths[where]-1)
                        dq=dq.index_copy(0,where,uq)
                        dv=dv.index_copy(0,where,uv)
                qnew=rotate(rms((qraw+dq).reshape(len(x),-1,HEAD),attn.q_norm),
                            rope[0][0,0,-1],rope[1][0,0,-1])
                kk=k.repeat_interleave(2,1).float()
                def read(queries,values):
                    prob=(torch.einsum('bhd,bhtd->bht',queries.float(),kk)/(HEAD**.5)).softmax(-1).to(values.dtype)
                    return torch.einsum('bht,bhtd->bhd',prob,values.repeat_interleave(2,1)).flatten(1)
                vnew=v+dv.reshape(len(x),x.size(1),v.size(1),HEAD).transpose(1,2)
                diff=attn.o_proj(read(qnew,vnew)-read(q[:,:,-1],v))
                if gate_weight is not None:diff=diff*gate_weight[:,None].to(diff.dtype)
                out=write.clone()
                out[:,-1]+=diff
                return out
        return self.raw.scores(ids,(lengths-1)[:,None],hook=hook)[:,0]

    @torch.no_grad()
    def features(self,ids,lengths):
        # Post-hoc true residual spectrum at the current warm checkpoint, original singular values retained.
        raw=self.raw;at=raw.layers[13].attn
        if self.tail is None:
            effective=(at.qkv.weight.float()+raw.updates['13'].weight()).detach().cpu().reshape(-1,HEAD,1024)
            remainder=[]
            for each in effective:
                u,s,v=torch.linalg.svd(each,full_matrices=False)
                remainder.append((u[:,8:]*s[8:])@v[8:])
            self.tail=torch.cat(remainder).to(at.qkv.weight)
        qpos=lengths-1;rope=raw.rope(ids);x=raw.embed(ids)
        for i,layer in enumerate(raw.layers):
            pre=rms(x,layer.pre)
            if i==13:break
            flat=layer.attn.qkv(pre)
            if str(i) in raw.updates:flat=flat+raw.updates[str(i)](pre)
            x=layer.finish(x,layer.attn.o_proj(layer.attn.attend(*layer.attn.qkv_heads(flat,rope))))
        q,k,v=at.qkv_heads(F.linear(pre,self.tail),rope)
        qi=q[torch.arange(len(ids),device=ids.device),:,qpos]
        kk=k.repeat_interleave(2,1);vv=v.repeat_interleave(2,1)
        score=torch.einsum('bhd,bhtd->bht',qi.float(),kk.float())/(HEAD**.5)
        valid=torch.arange(ids.shape[1],device=ids.device)[None,None,:]<=qpos[:,None,None]
        score.masked_fill_(~valid,-torch.inf)
        weights=score.softmax(-1);mass=weights[:,:,0].mean(1)
        def output(w):return at.o_proj(torch.einsum('bht,bhtd->bhd',w.to(v.dtype),vv).flatten(1)).float()
        first=torch.zeros_like(weights);first[:,:,0]=weights[:,:,0]
        energy=output(first).square().sum(1)/output(weights).square().sum(1).clamp_min(1e-20)
        weights[:,:,0]=0;weights/=weights.sum(-1,keepdim=True).clamp_min(1e-20)
        return output(weights),mass,energy
