"""Ablate the information used for choosing an O correction, the reused input, and its step size."""
import time, math, json, os, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from synthetic import World,LM,WIDTH,Expert,train_run,setup,warm,adam,evaluate,objective,gain,dense_gates,smoke,write_json,save_state
from world import BATCH,TARGETS,ANSWER,WARM,MIX,REPLAY
from split import delta

class RoutedWrite(Expert):
    def __init__(self,router,source,form,v,centering='none',learn=True):
        super().__init__('o',router,'full' if form=='full' else 'compact',v,v,learn)
        self.src=source
        self.kind=form
        self.centering=centering
        self.inc=False
        self.state=None
        self.intervene=None
        if form=='adapt':
            self.A=nn.Parameter(self.v.detach().clone())
        self.register_buffer('pi',torch.full((4,),.25,device=v.device))
    def hook(self,module,inputs,output):
        self.context=output
    def scores(self,x):
        if self.src=='read':return F.linear(gain(x),self.router)
        if self.src=='last':return F.linear(self.context,self.router)
        z=F.linear(self.context,self.router)
        if self.inc:
            assert z.size(1)==1
            if self.state is None:
                self.state=z.float()
                self.n=1
            else:
                self.state=self.state+z.float()
                self.n+=1
            return self.state/(self.n**.5)
        if self.deploy:
            self.state=z.float().sum(1,keepdim=True)
            self.n=z.size(1)
        return z.cumsum(1)/torch.arange(1,z.shape[1]+1,device=z.device,dtype=z.dtype).sqrt()[None,:,None]
    def weights(self):
        if self.centering=='none':return self.D
        return self.D-(self.D*self.pi[:,None,None]).sum(0)
    def forward(self,x,frozen=None):
        z=x if self.kind=='full'else x@(self.A if self.kind=='adapt'else self.v)
        scores=self.scores(x)
        self.context=None
        if self.deploy:
            gs,idx=scores.topk(2,-1)
            weights=gs.softmax(-1)
            mats=self.packed.index_select(0,idx.reshape(-1)).reshape(-1,2,WIDTH,z.size(-1))
            # Bounded gather at inference. No logits for counterfactual paths.
            reads=torch.bmm(mats.flatten(0,1),z.reshape(-1,1,z.shape[-1]).expand(-1,2,-1).reshape(-1,z.size(-1),1))
            return (reads.reshape(-1,2,WIDTH)*weights.reshape(-1,2,1)).sum(1).view_as(x)
        p=dense_gates(scores)
        if self.intervene is not None:p=self.intervene
        self.gates=p.detach()
        return delta(z,self.weights(),p)

def attach(m,s,source,form,definition,center='none',freeze=False):
    u,v=s['dirs'][definition]
    adapter=RoutedWrite(s['gate'],source,form,v,center,not freeze)
    m.adapter=adapter
    m.layers[1].n1.register_forward_hook(adapter.hook)
    return adapter
def factory(source,form,scale,center='none',freeze=False):
    def configure(m,w,s,definition,mode,lr):
        main=list(m.parameters())
        a=attach(m,s,source,form,definition,center,freeze)
        extra=[a.D]+([a.A]if form=='adapt'else [])
        return adam([{'params':main+[a.router],'lr':lr},{'params':extra,'lr':lr*scale}],lr,w.device)
    return configure

def condition_dirs(m,w,s):
    # Three disjoint stream minibatches from regular language only; no exception or task labels.
    store=[]
    W=m.layers[1].o.weight
    for ix in w.disc:
        tokens=w.bank[ix]
        tr={}
        y=m(tokens[:,:-1],trace=tr)
        hs,cs=tr['q'],tr['o']
        # Exact per-position gradient at the projection output, recovered by an identity hook below.
        storage={}
        hook=m.layers[1].o.register_forward_hook(lambda mod,args,out:storage.update(output=out))
        logits=m(tokens[:,:-1])
        hook.remove()
        g=torch.autograd.grad(objective(logits,tokens),storage['output'])[0]
        with torch.no_grad():
            a=F.linear(hs,s['gate'])
            t=torch.arange(1,a.size(1)+1,device=a.device).sqrt()[None,:,None]
            p=dense_gates(a.cumsum(1)/t)
            cur=dense_gates(F.linear(gain(cs),s['gate']))
            store.append((g.flatten(0,1),cs.flatten(0,1),p.flatten(0,1),cur.flatten(0,1)))
    maxima={}
    for which,field in [('contrast',2),('plain',None),('contrastread',3)]:
        if field:pi=torch.cat([a[field]for a in store]).mean(0)
        pieces=[]
        for record in store:
            g,c=record[:2]
            if field:
                p=record[field]-pi
                pieces.append(torch.einsum('nd,nk,ne->edk',g,c,p))
            else:pieces.append((g.T@c)[None])
        A=torch.stack(pieces)
        pool=A.sum(0)
        K=pool.flatten(0,1).T@pool.flatten(0,1)-A.flatten(0,2).T@A.flatten(0,2)
        K=(K+K.T)*.5/(len(A)*(len(A)-1))
        val,V=torch.linalg.eigh(K.double().cpu())
        maxima[which]=val.flip(0)[:12].tolist()
        s['dirs'][which]=(s['dirs']['S'][0],V[:,-8:].flip(1).float().to(w.device))
    return maxima

def name(source,form,definition,scale,center='none'):
    return f'{source}_{form}_{definition}_x{scale:g}_{center}'
def dry(root,seed,device='cpu'):
    w=World(seed,device)
    p=root/f'seed{seed}'
    b=warm(w,p/'pre')
    s=setup(b,w,'o')
    print('eig',condition_dirs(b,w,s)['contrast'][:2])
    cases=[(src,f,'S',factor) for src in ['read','prefix']for f in ['full','adapt']for factor in (1,4)]
    cases.extend([('prefix','fixed','S',4),('prefix','fixed','contrast',4),('prefix','adapt','contrast',4)])
    for source,form,d,scale in cases:
        code=name(source,form,d,scale)
        obj=train_run(w,b,s,p/code,'new',d,code,.001,trace_check=True,factory=factory(source,form,scale))
        mix,end=obj['hist'][-3],obj['hist'][-1]
        print(seed,code,round(mix['tail'],4),round(end['tail'],4),round(end['macro_acc'],4),round(end['unseen'],4),round(end['old'],4),
              'gates',round(end['gate_self'],3),round(end['gate_samejob'],3),round(obj['wall'],2))
if __name__=='__main__':
    import sys
    dry(Path(os.environ['ROOT'])/os.environ['DRY_PATH'],int(sys.argv[1]))
