"""Retain identical shared initialization and add ordinary transformer blocks as capacity controls."""
from model import TransformerBlock
from expert import Predictor
from torch import nn
from itertools import chain

class Deeper(Predictor):
    def __init__(self,arm,**kw):
        _,n,base=arm.split('_')
        assert n in ('1','2','3') and base in ('dense','gridpast1','one')
        super().__init__(base,**kw)
        self.arm=arm
        self.extra_layers=nn.ModuleList(TransformerBlock(self.dim,self.heads) for _ in range(int(n)))
        self.layers+=int(n)

    def encode(self,x):
        self._validate_tokens(x,'x')
        h=self.tok_emb(x)
        t=x.size(1)
        if t and len(x):
            cos=self.rope_cos[:,:,:t];sin=self.rope_sin[:,:,:t]
            for block in chain(self.blocks,self.extra_layers):h=block(h,cos,sin)
        return self.norm(h)

