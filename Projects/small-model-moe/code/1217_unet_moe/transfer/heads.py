"""Separate the input to a prediction function from the choice of function."""
from ss_model import Head
from torch.nn import functional as F
from function_bank import combine

ARMS=('name','joint','st','st_joint','s25','s50','h25','h50','sprod','hprod')

class Separated(Head):
    def __init__(self,mode):
        assert mode in ARMS
        super().__init__('flat')
        self.mode=mode

    def forward(self,prefix,name):
        d=self.words.embedding_dim
        x=F.layer_norm(self.read(prefix),(d,))
        z=F.layer_norm(self.words(name),(d,))
        if self.mode in ('name','joint','st','st_joint'):
            o=combine(x,z,self.bank,self.mode)
        else:
            grad='st' if self.mode.startswith('s') else 'name'
            k=.5 if self.mode.endswith('50') else .25
            shift=x*z if self.mode.endswith('prod') else z
            o=combine(x,z,self.bank,grad,(x+k*shift)/((1+k**2)**.5))
        o['logits']=self.pred(F.layer_norm(x+o['delta'],(d,)))
        return o

