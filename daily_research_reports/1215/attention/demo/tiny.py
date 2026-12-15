"""Two-layer transformer. The only augmented linear map belongs to a single actual attention projection."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from split import dense_gates,delta
from world import VOCAB,TARGETS
WIDTH=96
HEADS=4

def gain(z):return F.layer_norm(z,(WIDTH,))
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1=nn.LayerNorm(WIDTH)
        self.n2=nn.LayerNorm(WIDTH)
        self.q=nn.Linear(WIDTH,WIDTH,bias=False)
        self.k=nn.Linear(WIDTH,WIDTH,bias=False)
        self.v=nn.Linear(WIDTH,WIDTH,bias=False)
        self.o=nn.Linear(WIDTH,WIDTH,bias=False)
        self.mid=nn.Sequential(nn.Linear(WIDTH,WIDTH*2),nn.GELU(),nn.Linear(WIDTH*2,WIDTH))
    def forward(self,x,adapter=None,frozen=None,trace=None,past=None):
        b,t,h=x.shape
        z=self.n1(x)
        def project(which,u):
            if trace is not None:trace[which]=u
            y=getattr(self,which)(u)
            if adapter is not None and adapter.which==which:
                y=y+adapter(u,frozen)
            return y
        def split(y):return y.view(b,t,HEADS,h//HEADS).transpose(1,2)
        q=split(project('q',z))
        k=split(project('k',z))
        v=split(project('v',z))
        if past is not None:
            assert t==1
            k=torch.cat((past[0],k),dim=2)
            v=torch.cat((past[1],v),dim=2)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=(past is None))
        c=a.transpose(1,2).contiguous().view(b,t,h)
        x=x+project('o',c)
        return x+self.mid(self.n2(x)),(k,v)

class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.em=nn.Embedding(len(VOCAB),WIDTH)
        self.pos=nn.Embedding(TARGETS,WIDTH)
        self.layers=nn.ModuleList([Block(),Block()])
        self.norm=nn.LayerNorm(WIDTH)
        self.head=nn.Linear(WIDTH,len(VOCAB),bias=False)
        self.adapter=None
        nn.init.normal_(self.em.weight,std=.1)
        nn.init.normal_(self.pos.weight,std=.1)
    def forward(self,ids,frozen=None,trace=None,past=None,cache=False):
        start=past[0][0].shape[2] if past is not None else 0
        x=self.em(ids)+self.pos.weight[start:start+ids.shape[1]]
        new=[]
        for i,layer in enumerate(self.layers):
            x,kv=layer(x,self.adapter if i==1 else None,frozen,trace if i==1 else None,None if past is None else past[i])
            new.append(kv)
        y=self.head(self.norm(x))
        return (y,new) if cache else y

class Expert(nn.Module):
    def __init__(self,which,router,form='full',u=None,v=None,train_gate=False):
        super().__init__()
        self.which,self.form=which,form
        self.router=nn.Parameter(router.detach().clone(),requires_grad=train_gate)
        d=WIDTH if form=='full' else v.size(1)
        self.D=nn.Parameter(torch.zeros(4,WIDTH,d,device=router.device))
        if form!='full':
            self.register_buffer('u',u.detach().clone())
            self.register_buffer('v',v.detach().clone())
        self.deploy=False
        self.gates=None
    def weights(self):
        D=self.D
        if self.form in ('center','orth'):
            D=D-self.u@(self.u.T@D)
        if self.form=='center':
            D=D-D.mean(0,keepdim=True)
        return D
    def compile_weights(self):
        self.packed=self.weights().detach().contiguous()
        self.deploy=True
    def forward(self,x,frozen=None):
        z=x if self.form=='full' else x@self.v
        if self.deploy:
            if frozen is None:
                top,idx=F.linear(gain(x),self.router).topk(2,-1)
                weights=top.softmax(-1)
            else:weights,idx=frozen.topk(2,-1)
            # Only the selected matrices are fetched. No product over layer-wise expert choices.
            mats=self.packed.index_select(0,idx.reshape(-1)).reshape(-1,2,WIDTH,z.size(-1))
            return torch.einsum('bkij,bj,bk->bi',mats,z.reshape(-1,z.size(-1)),weights.reshape(-1,2)).view_as(x)
        p=dense_gates(F.linear(gain(x),self.router)) if frozen is None else frozen
        self.gates=p.detach()
        return delta(z,self.weights(),p)

def objective(logits,ids,reduction='mean'):
    return F.cross_entropy(logits.flatten(0,1),ids[:,1:].flatten(),reduction=reduction)
