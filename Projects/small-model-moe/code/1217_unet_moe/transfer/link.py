"""Use the exact same compact prediction head and optimizer; vary the information passed on."""
import torch,math
import torch.nn.functional as F
from ss_likelihood import normalise,expert
from compact import Compact

def source(label):
    mode,rest=label.split('_',1)
    if mode in ('mean','linked','stop','row','rowstop','who'):return 'cap_'+rest
    raise ValueError(label)

class Link(Compact):
    def __init__(self,label):
        super().__init__(source(label))
        self.arm=label
        self.flow=label.split('_')[0]

    def budget(self):
        b=super().budget()
        # The mean ablation needs the answers from all four experts at inference.
        if self.flow=='mean':
            b['linear_mac_if_sparse']+=3*(2*64*self.bank.hidden+16*64)
        if self.flow=='who':
            b['linear_mac_if_sparse']+=16*64
            b['linear_mac_executed']+=16*64
            b['cached_soft_mac']+=16*64
        b['extra_row_mixing']=self.flow.startswith('row')
        return b

    def backbone(self,prefix,name):
        k=self.bank
        x=normalise(self.read(prefix));z=normalise(self.words(name))
        scores=k.router(z).reshape(-1,2,4)
        direct=1.+2*k.refine(z)
        scaled=4*scores
        soft=(2*scaled/scaled.std(-1,keepdim=True,unbiased=False).clamp_min(2.)).softmax(-1)
        hard=torch.zeros_like(soft).scatter_(2,scores.argmax(-1,keepdim=True),1.)
        loads=hard.mean(0)
        aux=(4*(loads*soft.mean(0)).sum(-1)).mean()
        first=self.pred(normalise(x+expert(x,k.w1[:4],k.w2[:4]))).softmax(-1)
        raw=self.pred(expert(normalise(self.pred.weight.detach()),k.w1[4:],k.w2[4:]))
        raw=raw/raw.std(-1,keepdim=True,unbiased=False).clamp_min(1.)
        if self.flow.startswith('row'):
            off=raw.masked_fill(torch.eye(16,device=x.device,dtype=torch.bool),-torch.inf)
            # Every first answer can be passed through or revised, according to the chosen function.
            relative=raw.diagonal(dim1=-2,dim2=-1)-off.logsumexp(-1)+math.log(15.)
            keep=torch.sigmoid(direct[:,:,None]+relative[None])
            matrix=off.softmax(-1)
        else:
            keep=torch.sigmoid(direct)[:,:,None]
            matrix=raw.softmax(-1)
        def path(route):
            f=(route[:,0,:,None]*first.transpose(0,1)).sum(1)
            if self.flow.startswith('row'):
                feed=f.detach() if self.flow=='rowstop' else f
                source=(1.-keep)*feed[:,None]
                mixture=keep*f[:,None]+torch.bmm(source.transpose(0,1),matrix).transpose(0,1)
            else:
                if self.flow=='mean': feed=first.mean(0)
                elif self.flow=='stop': feed=f.detach()
                elif self.flow=='who': feed=self.pred(x).softmax(-1)
                else: feed=f
                changed=(feed[None]@matrix).transpose(0,1)
                mixture=keep*f[:,None]+(1.-keep)*changed
            pred=(route[:,1,:,None]*mixture).sum(1).clamp_min(1e-10).log()
            return pred,f
        logits,f=path(soft)
        d=dict(logits=logits,weights=.5*hard.flatten(1),aux=aux,loads=.5*loads.flatten())
        if not self.training:
            mass=(keep*f[:,None]).sum(-1)
            d.update(hard_logits=path(hard)[0],soft_routes=soft.flatten(1),direct=(mass*soft[:,1]).sum(-1))
        return d

