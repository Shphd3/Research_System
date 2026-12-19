"""The small conditional component updates the representation seen by the shared decoder."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from metric_write import Metric,Projection,CONDITIONS
from ss_model import Head

def parse(label):
    kind,mode,g=label.split('_')
    assert kind in ('unb','aux','par','cap','pause','ser','t4')
    assert mode[0] in ('c','d','w','n','s') and mode[1:] in CONDITIONS
    return kind,mode,float(g)

def plan(mode):
    # All but 'w' (out-of-budget diagnostic) and 'n' (narrower diagnostic)
    # have 8*(2*64*56) + 8192 parameters in specialist paths.
    width={'w':64,'n':48}.get(mode[0],56)
    v,h={'d':(32,8),'s':(32,16)}.get(mode[0],(16,16))
    if mode[0]=='s':width=48
    return width,v,h

class Compact(Metric):
    def __init__(self,arm):
        self.kind,mode,self.gain=parse(arm)
        Head.__init__(self,'flat')
        self.arm=arm
        self.shrink=.005
        self.smooth=.05
        w,self.v,self.h=plan(mode)
        self.private=nn.Parameter(torch.zeros(32*self.v,self.h))
        a=self.bank
        if w!=64:
            a.w1=nn.Parameter(a.w1[:,:,:w].detach().clone().contiguous())
            a.w2=nn.Parameter((a.w2[:,:w]*math.sqrt(64/w)).detach().clone().contiguous())
            a.hidden=w
        self.sides=CONDITIONS[mode[1:]]
        self.damping={'d5':.005,'d05':.0005}.get(mode[1:],.001)
        self.register_buffer('evidence',torch.zeros(self.v,self.v))
        self.register_buffer('context',torch.zeros(32,32))
        self.register_buffer('examples',torch.zeros((),dtype=torch.long))

    def budget(self):
        w=self.bank.hidden
        n=sum(p.numel() for p in self.parameters())
        p=self.private.numel()
        assert n==9216+8*128*w+p
        prefix=96*64+64*12
        pred=64*16
        e=2*w*64
        extra=p+16*self.h
        create=0
        if self.kind in ('aux','unb'):
            soft=prefix+8*e+pred
            hard=prefix+2*e+pred
        elif self.kind=='par':
            soft=prefix+8*(e+pred)+128
            hard=prefix+2*(e+pred)
        else:
            soft=prefix+4*(e+pred)+128+4*16*16
            hard=prefix+e+pred+16*16
            create=4*16*(e+pred)//128
        widths=[32 if key=='context' else self.v for key in self.sides]
        return dict(total=n,trainable=n,linear_mac_if_sparse=hard+extra,linear_mac_executed=soft+create+extra,
                    activated_hidden=2*w,count=8,router_mac=768,cached_soft_mac=soft+extra,
                    training_batch=128,active_train_width=8*w,joint_features=32*self.v,
                    full_features=32*self.v,coarse_teacher=soft+create,
                    elementwise_products_excluded=32*self.v,fast_params=p,
                    metric_mac_per_train_example=sum(2*q*q+28*q**3//128 for q in widths),
                    metric_optimizer_scalars=sum(q*q for q in widths),training_state_scalars=1025+self.v**2)

    def forward(self,prefix,name):
        out=self.backbone(prefix,name)
        x=F.normalize(prefix.detach()[:,:self.v],dim=1)
        z=F.normalize(self.words(name).detach()[:,:32],dim=1)
        read=self.combine(z,x)
        if self.training:
            write=self.combine(self.update(z,'context'),self.update(x,'evidence'))
            self.examples.add_(read.shape[0])
            h=Projection.apply(read,write,self.private)
        else:
            h=read@self.private
        corr=h@F.normalize(self.pred.weight.detach()[:,:self.h],dim=1).T
        def adjust(l):
            p=l.detach().exp()
            return ((1-self.smooth)*p+self.smooth/p.shape[-1]).log()+corr
        out['coarse']=out['logits']
        out['logits']=adjust(out['coarse'])
        if 'hard_logits' in out:
            out['hard_coarse']=out['hard_logits']
            out['hard_logits']=adjust(out['hard_coarse'])
        return out

@torch.no_grad()
def update_(bank,lr_scale,gain,batch,shrink=0.):
    assert bank.numel() in (8192,16384) and bank.is_leaf and bank.grad.shape==bank.shape
    s=lr_scale.reshape(()).to(bank.dtype)
    bank.mul_(1-shrink*s)
    bank.addcmul_(bank.grad,float(gain*batch)*s,value=-1.)
    return bank

