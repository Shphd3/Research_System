"""Semantic expert chain and a separate hidden correction on the conjunction of two features.

No task membership, support list, identity of old examples or oracle answer used by forward.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from ss_model import Head
from ss_likelihood import expert,normalise
from product_features import make_key,read_delta

def parse(key):
    kind,k,g=key.split('_')
    assert kind in ('ser','par','unb','aux','pause','kl','pausekl','cap','t4')
    key_mode={'dot':'product','sum':'sum','only':'content'}[k]
    return kind,key_mode,float(g)

class Factor(Head):
    def __init__(self,arm):
        self.kind,self.key_mode,self.gain=parse(arm)
        super().__init__('flat')
        self.arm=arm
        self.keep=192
        self.shrink=.005
        self.smooth=.05
        self.sparse_read=False
        self.private=nn.Parameter(torch.zeros(512,32))
        # Same random tensor slices and rescaling regardless of route family.
        k=self.bank
        k.w1=nn.Parameter(k.w1[:,:,:48].detach().clone().contiguous())
        k.w2=nn.Parameter((k.w2[:,:48]*math.sqrt(64/48)).detach().clone().contiguous())
        k.hidden=48

    def budget(self):
        n=sum(p.numel() for p in self.parameters())
        assert n==74752
        e=2*48*64; pred=64*16
        prefix=96*64+64*12
        if self.kind in ('aux','unb'):
            soft=prefix+8*e+pred
            sparse=prefix+2*e+pred
            construction=0
        elif self.kind=='par':
            soft=prefix+8*(e+pred)+128
            sparse=prefix+2*(e+pred)
            construction=0
        else:
            soft=prefix+4*(e+pred)+128+4*16*16
            sparse=prefix+e+pred+16*16
            construction=4*16*(e+pred)//128
        dense_res=512*32+32*16
        sparse_res=self.keep*32+32*16
        return dict(total=n,trainable=n,linear_mac_if_sparse=sparse+sparse_res,
                    linear_mac_executed=soft+construction+dense_res,
                    activated_hidden=96,count=8,router_mac=768,cached_soft_mac=soft+sparse_res,
                    training_batch=128,active_train_width=384,joint_features=self.keep,
                    full_features=512,coarse_teacher=soft+construction,
                    elementwise_products_excluded=512,fast_params=self.private.numel())

    def backbone(self,prefix,name):
        if self.kind in ('aux','unb'):
            out=super().forward(prefix,name)
            out['logits']=out['logits'].log_softmax(-1)
            return out
        k=self.bank
        x=normalise(self.read(prefix));z=normalise(self.words(name))
        s=k.router(z).reshape(-1,2,4)
        gate=torch.sigmoid(1+2*k.refine(z))
        scaled=4*s
        if self.kind=='cap':
            scaled=2*scaled/scaled.std(-1,keepdim=True,unbiased=False).clamp_min(2.)
        soft=F.softmax(scaled,-1)
        hard=torch.zeros_like(soft).scatter_(2,s.argmax(-1,keepdim=True),1.)
        loads=hard.mean(0)
        penalty=4*(loads*soft.mean(0)).sum(-1)
        if self.kind in ('kl','pausekl'):
            divergence=-(4*soft[:,0].mean(0).clamp_min(1e-8)).log().mean()
            aux=(divergence+penalty[1])*.5
        else:aux=penalty.mean()
        first=self.pred(normalise(x+expert(x,k.w1[:4],k.w2[:4]))).softmax(-1)
        if self.kind=='par':
            other=self.pred(normalise(x+expert(x,k.w1[4:],k.w2[4:]))).softmax(-1)
        else:
            basis=normalise(self.pred.weight.detach())
            raw=self.pred(expert(basis,k.w1[4:],k.w2[4:]))
            if self.kind=='t4':raw=raw*.25
            if self.kind=='cap':raw=raw/raw.std(-1,keepdim=True,unbiased=False).clamp_min(1.)
            matrix=raw.softmax(-1)
        def path(route):
            f=(route[:,0,:,None]*first.transpose(0,1)).sum(1)
            if self.kind=='par':
                changed=other.transpose(0,1)
            else:
                changed=(f[None]@matrix).transpose(0,1)
                if self.training and self.kind in ('pause','pausekl'):
                    # Forward unchanged. Hold the transition fixed on already explained items.
                    no_change=(f[None]@matrix.detach()).transpose(0,1)
                    changed=torch.where((gate.detach()>=.5)[:,:,None],no_change,changed)
            mixture=gate[:,:,None]*f[:,None]+(1.-gate[:,:,None])*changed
            return (route[:,1,:,None]*mixture).sum(1).clamp_min(1e-10).log()
        out=dict(logits=path(soft),weights=.5*hard.flatten(1),aux=aux,loads=.5*loads.flatten())
        if not self.training:
            out.update(hard_logits=path(hard),soft_routes=soft.flatten(1),direct=(gate*soft[:,1]).sum(-1))
        return out

    def forward(self,prefix,name):
        out=self.backbone(prefix,name)
        # This is a write to hidden units with a shared decoder. No tables indexed by data labels.
        key=make_key(prefix[:,:32].detach(),self.words(name).detach()[:,:16],self.key_mode,self.keep)
        corr=read_delta(key,self.private,self.pred.weight.detach()[:,:32],self.sparse_read,self.keep)
        def adjust(l):
            p=l.detach().exp()
            return ((1.-self.smooth)*p+self.smooth/p.shape[-1]).log()+corr
        out['coarse']=out['logits']
        out['logits']=adjust(out['coarse'])
        if 'hard_logits' in out:
            out['hard_coarse']=out['hard_logits']
            out['hard_logits']=adjust(out['hard_coarse'])
        return out

