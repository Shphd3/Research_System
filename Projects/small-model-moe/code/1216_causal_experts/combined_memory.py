"""Use the same conditional operators for a shared event and independently accumulated errors."""
import torch
from contrast_route import ContrastRoute
from combined_state import SharedAndGrouped,combine_latent


class CombinedMemory(ContrastRoute):
    def __init__(self,arm,**kw):
        # combined_{pool}_{gate}_{initial}_{choice}_{contrast...}
        p,pool,gate,mix,choice,base=arm.split('_',5)
        if p!='combined' or choice not in ('query','uniform','local','context'):
            raise ValueError(arm)
        if mix not in ('10','25','50','75','90'):raise ValueError(arm)
        super().__init__(base,**kw)
        self.arm,self.base_arm=arm,base
        self.choice=choice
        self.mix_mode=gate
        self.shared_grouped=SharedAndGrouped(self.dim,self.salient_experts,self.salient_dim,
                        pool,('dynamic' if gate in ('eventonly','contextonly') else gate),int(mix)/100.)

    def _run(self,x,disable,return_traces):
        if self.mix_mode in ('eventonly','contextonly'):
            d={disable} if isinstance(disable,str) else set(disable)
            d.add(self.mix_mode)
            disable=d
        return super()._run(x,disable,return_traces)

    def _read_route(self,h,x,common,disable_set):
        full=super()._read_route(h,x,common,disable_set)
        if self.choice=='query':return full
        if self.choice=='uniform':
            rest=full[...,1:]
            return torch.cat([full[...,:1],rest.mean(-1,keepdim=True).expand_as(rest)],dim=-1)
        # Identical parameter set and forward calls, with one query source ablated.
        # Keep the scalar gain independent of which source is ablated.
        from contrast_route import contrasts
        logits=self.operator_both(h).float()
        if self.choice=='local':
            from torch.nn import functional as F
            from queries import _LAG_WINDOW
            v=F.embedding(x,self.query_q).float()
            if x.shape[1]>1:
                p=common[0][:,:-1,:].detach().exp()
                pred=(p.to(self.query_q.dtype)@self.query_q).float()
                v=torch.cat([v[:,:1,:],v[:,1:,:]-pred],dim=1)
            lag=F.pad(v,(0,0,_LAG_WINDOW-1,0)).unfold(1,_LAG_WINDOW,1)
            logits=8.*(lag*self.query_k.float().flip(0)).sum(-1)
        q=contrasts(logits,self.contrast_mode,self.contrast_scale,self.contrast_floor)
        gain=full[...,1:].sum(-1,keepdim=True)
        return torch.cat([full[...,:1],gain*q+0.*full[...,1:]],-1)

    def revise(self,z,state,r):
        if state.shape[-2:]!=(self.salient_experts+1,self.salient_dim):raise ValueError(state.shape)
        if torch.is_autocast_enabled():
            # Match the precision of the existing BF16 routed operator projection.
            E,K=self.salient_experts,self.salient_dim
            proj=torch.bmm(state[...,1:,:].reshape(-1,E,K).transpose(0,1),self.operator_a)
            mix=proj.float().transpose(0,1).reshape(*state.shape[:-2],E,K)
            weight=r[...,1:].float()
            v=state[...,0,:]*weight.sum(-1,keepdim=True)+(mix*weight[...,None]).sum(-2)
        else:
            v=combine_latent(state,r,self.operator_a)
        correction=(v.to(self.salient_u.dtype)@self.salient_u.T).float()
        return z.float()+2.*correction

