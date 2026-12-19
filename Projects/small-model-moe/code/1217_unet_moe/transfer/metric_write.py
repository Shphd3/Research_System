"""Compare the same forward reading with different directions of parameter updates.

The separate correction is a supervised hidden projection. It is not a table of seen pairs.
Training statistics here never receive an output label, a grouping or an occurrence tag.
"""
import torch
import torch.nn.functional as F
from factor import Factor
from stream_metric import dual_key

CONDITIONS={'raw':(), 'v':('evidence',), 'u':('context',), 'uv':('context','evidence'),
            'd5':('context','evidence'), 'd05':('context','evidence')}
def parse(label):
    m,k,g=label.split('_')
    assert k in CONDITIONS
    return m,k,float(g)

class Projection(torch.autograd.Function):
    """Forward: kB. The optimizer applies a per-example left preconditioner to dB."""
    @staticmethod
    def forward(ctx,k,write,bank):
        assert not k.requires_grad and not write.requires_grad
        ctx.save_for_backward(write)
        return k @ bank
    @staticmethod
    def backward(ctx,grad):
        write,=ctx.saved_tensors
        return None,None,write.T @ grad

class Metric(Factor):
    def __init__(self,arm):
        m,k,g=parse(arm)
        super().__init__(m+'_dot_'+str(g))
        self.arm=arm
        self.sides=CONDITIONS[k]
        self.damping={'d5':.005,'d05':.0005}.get(k,.001)
        # A stream matrix is optimizer state. It is excluded from the deployed model.
        self.register_buffer('evidence',torch.zeros(32,32))
        self.register_buffer('context',torch.zeros(32,32))
        self.register_buffer('examples',torch.zeros((),dtype=torch.long))

    def budget(self):
        b=super().budget()
        # Replace the old 512 x 32 sparse key and its decoder with dense 1024 x 16.
        b['linear_mac_executed']-=16*16
        b['linear_mac_if_sparse']+=(512-self.keep)*32-16*16
        b['cached_soft_mac']+=(512-self.keep)*32-16*16
        b.update(full_features=1024, joint_features=1024, elementwise_products_excluded=1024,
                 metric_mac_per_train_example=len(self.sides)*(2*32*32+28*32**3//128),
                 metric_optimizer_scalars=32*32*len(self.sides),training_state_scalars=2049)
        return b

    @staticmethod
    def combine(a,b):
        return (a[:,:,None]*b[:,None]).flatten(1)

    @torch.no_grad()
    def update(self,x,attribute):
        if attribute not in self.sides:
            return x
        state=getattr(self,attribute)
        u,c=dual_key(x,state,rate=.125,damping=self.damping,steps=14)
        state.copy_(c)
        return u

    def forward(self,prefix,name):
        out=self.backbone(prefix,name)
        x=F.normalize(prefix.detach()[:,:32],dim=1)
        z=F.normalize(self.words(name).detach()[:,:32],dim=1)
        read=self.combine(z,x)
        B=self.private.view(1024,16)
        if self.training:
            write=self.combine(self.update(z,'context'),self.update(x,'evidence'))
            self.examples.add_(read.shape[0])
            h=Projection.apply(read,write,B)
        else:
            h=read@B
        corr=h@F.normalize(self.pred.weight.detach()[:,:16],dim=1).T
        def adjust(l):
            p=l.detach().exp()
            return ((1-self.smooth)*p+self.smooth/p.shape[-1]).log()+corr
        out['coarse']=out['logits']
        out['logits']=adjust(out['coarse'])
        if 'hard_logits' in out:
            out['hard_coarse']=out['hard_logits']
            out['hard_logits']=adjust(out['hard_coarse'])
        return out

