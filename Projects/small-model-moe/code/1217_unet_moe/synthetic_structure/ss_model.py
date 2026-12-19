"""The trainable branch receives only a U53 representation and a random name."""
import math
import torch
from torch import nn
import torch.nn.functional as F

from gates import Bank

MODES = ('flat0','flat','shared','residual','all_residual','nested')
D = 64


class Serial(Bank):
    """Use the shared update for all seven successors. No extra expert."""
    def forward(self, x, z):
        a = F.gelu(x @ self.w1[0]) @ self.w2[0]
        inner = (x+a)[None].expand(7,-1,-1)
        rest = torch.bmm(F.gelu(torch.bmm(inner,self.w1[1:])),self.w2[1:])
        y = torch.cat([a.unsqueeze(0),rest]).transpose(0,1)
        s = self.router(z)
        scores = torch.cat((s[:,:4],s[:,4:]+self.refine(x)),dim=1)
        pick = 1+scores[:,1:].argmax(-1)
        idx = torch.stack([torch.zeros_like(pick),pick],dim=1)
        weights = torch.zeros_like(scores).scatter(1,idx,scores.gather(1,idx).softmax(-1))
        delta = (weights.unsqueeze(-1)*y).sum(1)
        loads = F.one_hot(idx,8).float().mean((0,1))
        aux = 14*torch.dot(loads[1:],scores[:,1:].softmax(1).mean(0))
        return dict(delta=delta,weights=weights,loads=loads,aux=aux,scores=scores)


class Head(nn.Module):
    def __init__(self, mode, dim=D):
        super().__init__()
        self.mode = mode
        self.read = nn.Linear(96,dim,bias=False)
        self.words = nn.Embedding(20,dim)
        self.pred = nn.Linear(dim,16,bias=False)
        self.bank = (Serial(dim,dim,'residual') if mode=='all_residual' else
                     Bank(dim,dim,'flat' if mode=='flat0' else mode))
        nn.init.normal_(self.words.weight, std=.8)

    def forward(self, prefix, name):
        z = self.words(name)
        x = F.layer_norm(self.read(prefix) + z, (z.shape[-1],))
        a = self.bank(x,x)
        a['logits'] = self.pred(F.layer_norm(x+a['delta'], (x.shape[-1],)))
        return a

    def budget(self):
        b = self.bank
        common = self.read.weight.numel()+self.pred.weight.numel()
        route = b.router.weight.numel()+b.refine.weight.numel()
        per_expert = b.w1[0].numel()+b.w2[0].numel()
        total = common + route + self.words.weight.numel() + b.experts * per_expert
        assert total==sum(p.numel() for p in self.parameters())
        return dict(total=total,trainable=total,linear_mac_if_sparse=common+route+2*per_expert,
                    linear_mac_executed=common+route+b.experts*per_expert,
                    activated_hidden=b.hidden*2,count=b.experts,router_mac=route)


def build(mode):
    if mode in MODES:
        return Head(mode)
    from ss_extra import construct
    return construct(mode)


def coefficient(mode):
    return 0. if mode=='flat0' else .01

