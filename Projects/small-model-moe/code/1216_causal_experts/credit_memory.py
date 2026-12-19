"""Use the benefit of yesterday's provisional prediction to assign today's revealed error.

A two-pass associative head. The provisional pass never depends on an updated write.
All positions can therefore be trained in parallel, even in the post-read variant.
"""
import torch
from associative import Associative, _RMS_EPS
from credit_pool import credit_assignment, pool_writes


class CreditedMemory(Associative):
    def __init__(self, arm, **kwargs):
        # credit_<source>_<treatment>_<hundredths>_<assoc variant>
        prefix,source,treatment,amount,base=arm.split('_',4)
        if prefix!='credit' or source not in {'post','prior','unscaled','observed'}:
            raise ValueError(arm)
        if treatment not in {'gain','grad','oppose','roll','share','none'}:
            raise ValueError(arm)
        if amount not in {'0','5','10','25','50','75','100','150','200'}:
            raise ValueError(arm)
        if not base.startswith('assoc_select_'):
            raise ValueError(arm)
        super().__init__(base,**kwargs)
        if self.assoc_pool not in ('raw','center'):
            raise ValueError(arm)
        self.credit_source=source
        self.credit_mode=treatment
        self.credit_amount=int(amount)/100.
        self.arm=arm

    @torch.no_grad()
    def provisional_evidence(self,common,x,D,u,r,q,values):
        """For position t use next observation x[t+1] only within credit_assignment's shift.

        The zero row at the right boundary is never used. The correction inside the
        provisional posterior uses the same vocabulary logits, gates and positions
        as the first pass. Under autocast, the two wide projections use BF16.
        """
        U=self.study_u
        if x.shape[1]==1:
            return D.new_zeros(D.shape)
        if self.credit_source=='prior':
            e=D[:,1:]
        elif self.credit_source=='observed':
            e=U[x[:,1:]].float()
        else:
            lp,g,a=common
            if self.credit_source=='post':
                latent=self.revise(u,r,q,values)
                delta=(latent.to(U.dtype)@U.T).float()
                lp=(lp+delta).log_softmax(-1)
            post=self._public_posterior((lp,g,a),x)[:,1:,None]
            p=lp[:,:-1].exp()
            e=post*(U[x[:,1:]].float()-(p.to(U.dtype)@U).float())
        return torch.cat([e,torch.zeros_like(D[:,:1])],1)

    def reroute_writes(self,common,x,D,u,r,q,values,key_logits,disabled):
        evidence=self.provisional_evidence(common,x,D,u,r,q,values)
        amount=0. if 'nocredit' in disabled else self.credit_amount
        weights,benefit=credit_assignment(key_logits,q,values,r,self.assoc_beta,evidence,
                                          self.credit_mode,amount)
        if 'equalwrite' in disabled:weights=torch.ones_like(weights)
        if 'rollwrite' in disabled:weights=torch.roll(weights,shifts=1,dims=-1)
        T=pool_writes(weights,D,self.assoc_pool)
        T=T*torch.rsqrt(T.square().mean((-1,-2),keepdim=True)+_RMS_EPS)
        E=self.assoc_experts
        K=self.assoc_dim
        pooled=T.reshape(-1,E,K).transpose(0,1).to(self.assoc_b.dtype)
        out=torch.bmm(pooled,self.assoc_b.transpose(-2,-1)).float()
        return out.transpose(0,1).reshape(*D.shape[:2],E,K),weights,benefit

