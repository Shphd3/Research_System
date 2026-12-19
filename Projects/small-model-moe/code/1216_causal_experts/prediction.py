"""Same-backbone ablations: CPLM equations 2-7, untied low-rank bias, and causal tilt."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from expert import Predictor

class CopyPaste(Predictor):
    """Godey et al., https://arxiv.org/abs/2610.19247, adapted to our tied baseline.
    There is no external copy supervision. The sink restores normal vocabulary mass.
    """
    def __init__(self,arm='cplm',**kw):
        super().__init__('dense',**kw)
        self.arm=arm
        self.cp_key=nn.Linear(self.dim,self.dim,bias=False)
        self.cp_query=nn.Linear(self.dim,self.dim,bias=False)
        self.extra=nn.Linear(self.dim,1,bias=False)
        self.sink=nn.Parameter(torch.randn(self.dim)*.02)
        for w in (self.cp_key,self.cp_query,self.extra):nn.init.normal_(w.weight,std=.02)
    def predict(self,x,disable=()):
        h=self.encode(x)
        logits=self.lm_head(h).float()
        base=logits.log_softmax(-1)
        if 'memory' in disable:return base,None,None
        t=x.shape[1]
        q=self.cp_query(h)
        key=self.cp_key(h)
        score=(q@key.transpose(1,2)).float()/math.sqrt(self.dim)
        score=score.masked_fill(torch.ones((t,t),device=x.device,dtype=torch.bool).triu(1),-torch.inf)
        alpha=score.softmax(-1)
        trigger=(self.extra(h).float()-logits.logsumexp(-1,keepdim=True)).sigmoid()
        sentinel=(q.float()*self.sink).sum(-1,keepdim=True)/math.sqrt(self.dim)
        not_sink=(score.logsumexp(-1,keepdim=True)-sentinel).sigmoid()
        lam=trigger if 'sink' in disable else trigger*not_sink
        return base,torch.cat((1.-lam,lam),-1),alpha[:,None]

class Vocabulary(Predictor):
    """Use the same vocabulary path alone or under the same positional readout."""
    def __init__(self,arm,**kw):
        kind,n,control,readout=arm.split('_')
        super().__init__(readout,**kw)
        self.arm=arm;self.vkind=kind
        n=int(n)
        if kind=='tilt':
            from tilt import Tilt
            self.tilt=Tilt(self.vocab,self.dim,n,history=control!='static',decay=.75 if control=='brief' else .94)
        elif kind=='factor':
            self.factor_hidden=nn.Linear(self.dim,n,bias=False)
            self.factor_word=nn.Linear(n,self.vocab,bias=False)
            nn.init.normal_(self.factor_hidden.weight,std=.02)
            nn.init.normal_(self.factor_word.weight,std=.02)
        else:raise ValueError(arm)

    def vocabulary(self,x,h,disable):
        logits=self.lm_head(h).float()
        if 'lexical' in disable:return logits.log_softmax(-1),None
        if self.vkind=='factor':
            offset=self.factor_word(self.factor_hidden(h)).float()
            return (logits+offset).log_softmax(-1),None
        # Disjoint control names, so that the readout and the lexical experts
        # can be intervened on separately.
        flags=[v[4:] for v in disable if v.startswith('lex_')]
        self.tilt.trusted_inputs=self.trusted_inputs
        answer=self.tilt(x,h,logits.log_softmax(-1),flags)
        return answer[0],answer[1]

    def predict(self,x,disable=()):
        h=self.encode(x)
        base,_=self.vocabulary(x,h,disable)
        if not self.parts or 'memory' in disable:return base,None,None
        return (base,*self.address(h,x,base,disable))
