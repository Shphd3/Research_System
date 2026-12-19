"""P0/P1 supplementary transfer experiment. Role separation changes real training parameters."""
from common import *
import e11
from e11 import sched,Model,tensor
from e12data import seeds,arms,raw,inputs
from torch import nn
end=8192
milestones=[1024,4096,8192]
class QueryWord(nn.Module):
    def __init__(self,old,seed,std,independent):
        super().__init__()
        self.old=old
        weight=old.weight[39:55].detach().clone()
        if independent:
            weight.normal_(std=std,generator=torch.Generator().manual_seed(700000+seed))
        self.q=nn.Embedding.from_pretrained(weight,freeze=False)
        self.on=True
    def forward(self,x):
        r=self.old(x)
        if self.on:r[:,37]=self.q(x[:,37]-39)
        return r
class RoleKey(nn.Module):
    def __init__(self,old,pos):
        super().__init__()
        self.pos=pos
        self.old=old
        self.added=nn.Parameter(old.weight.detach().clone())
        self.on=True
    def forward(self,x):
        val=self.old(x)
        if self.on:
            # R4 uses this same switch for all four passes. No future word is needed.
            val[:,self.pos]=F.linear(x[:,self.pos],self.added)
        return val
def factory(seed,arm):
    base=Model(seed,'J')
    if arm in ('IU','IR'):
        base.tok_emb=QueryWord(base.tok_emb,seed,base.cfg.init_std,arm=='IR')
    if arm in ('IK','IKshift'):
        base.layer.w_k=RoleKey(base.layer.w_k,37 if arm=='IK' else 38)
    delta={'IU':1536,'IR':1536,'IK':9216,'IKshift':9216}.get(arm,0)
    assert sum(p.numel() for p in base.parameters())==92256+delta
    base.arm=arm
    base.seed=seed
    return base
def controls(m,tr,ev,arm,dev):
    x=tensor(ev['rare']['x'][:64],dev)
    z=factory(m.seed,arm).to(dev)
    ordinary=factory(m.seed,'J').to(dev)
    control=ordinary(x)
    new=z(x)
    err=(new-control).abs().max().item()
    assert err>1e-6 if arm=='IR' else err<1e-4,(arm,err)
    off_error=0.
    if arm in ('IU','IR','IK','IKshift'):
        which=(lambda a:a.tok_emb) if arm in ('IU','IR') else (lambda a:a.layer.w_k)
        which(z).on=False
        off_error=float((z(x)-control).abs().max())
        assert off_error<1e-4
        on=m(x)
        which(m).on=False
        off=m(x)
        assert (on-off).abs().max()>1e-7
        which(m).on=True
        assert (m(x)-on).abs().max()<1e-5
    ans=e11.evaluate(m,e11.take(ev['rare'],64),dev,Path(os.environ['OUT'])/'smoke'/str(m.seed)/arm/'rare_smoke.npz')
    assert ('G' in ans)==(arm in arms[:4])
    return dict(initial_error=err,off_error=off_error)
if __name__=='__main__':e11.run(sys.modules[__name__])
