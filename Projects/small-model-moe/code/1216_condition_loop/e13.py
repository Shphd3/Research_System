"""E13 One pass with role-based, causal visibility. No target-dependent mask."""
from common import *
from e13data import seeds,arms,raw,inputs,CODE
import e11
from e11 import sched,Model,tensor
end=8192
milestones=[1024,4096,8192]
def chart(role):
    records={int(i):[int(i)-5,int(i)-3] for i in CODE}
    ask={44:[37,40]}
    if role=='J':return 0,{}
    if role=='Rec':return 0,records
    if role=='Ask':return 0,ask
    if role=='Filler':return 0,{**{int(i):[int(i)-4,int(i)-1] for i in CODE},44:[36,39]}
    assert role in ('Both','Novel','Late')
    return 2 if role=='Late' else 0,{**records,**ask}
def validate(mask,arm):
    assert not mask.triu(1).any() and mask.any(-1).all()
    t,rows=chart(arm)
    for j in range(4):
        for i in range(45):
            expected=rows[i] if j==t and i in rows else list(range(i+1))
            assert torch.where(mask[j,0,0,i])[0].tolist()==expected
class FixedMask(Model):
    def __init__(self,seed,arm):
        super().__init__(seed,'J')
        self.arm=arm;self.seed=seed
        self.register_buffer('reading',self.causal.repeat(4,1,1,1,1),persistent=False)
        self.set_role(arm)
        validate(self.reading,arm)
    def set_role(self,role):
        self.reading.copy_(self.causal.expand_as(self.reading))
        t,rows=chart(role)
        for i,allowed in rows.items():
            self.reading[t,0,0,i]=False
            self.reading[t,0,0,i,allowed]=True
    def mask_at(self,j):return self.reading[j]
    def forward(self,x,history=False):
        h=self.tok_emb(x)+self.pos_emb(self.positions)
        states=[h]
        for j,b in enumerate(self.layers()):
            h=b(h,self.mask_at(j))
            if history:states.append(h)
        y=self.head(self.ln_o(h[:,-1]))
        return (y,states) if history else y
def factory(seed,arm):return FixedMask(seed,arm)
@torch.no_grad()
def controls(m,tr,ev,arm,dev):
    x=tensor(ev['rare']['x'][:64],dev)
    z=factory(m.seed,arm).to(dev)
    orig=Model(m.seed,'J').to(dev)
    assert z.digest()==orig.digest()
    y=z(x)
    z.set_role('J')
    err=(z(x)-orig(x)).abs().max().item()
    assert err<1e-4
    z.set_role(arm)
    assert (z(x)-y).abs().max()<1e-5
    damaged=z.reading.clone()
    damaged[2,0,0,4,16]=True
    try:validate(damaged,arm)
    except AssertionError:pass
    else:raise AssertionError('future position unrejected')
    # Labels are never present. Swapping the final two query words cannot affect earlier positions.
    x2=x.clone();x2[:,40:]=x[:,40:].roll(4,0)
    (_,hs),(_,ht)=m(x,True),m(x2,True)
    suffix=max(float((v[:,:40]-w[:,:40]).abs().max()) for v,w in zip(hs,ht))
    assert suffix<1e-4
    if arm=='Both':
        # A changed query affects no record. A changed clause cannot yet change the first read of the question.
        x2=x.clone();x2[:,2]=x[:,2].roll(16)
        _,hg=m(x2,True)
        assert (hg[1][:,44]-hs[1][:,44]).abs().max()<1e-4
        assert (hg[1][:,CODE[1:]]-hs[1][:,CODE[1:]]).abs().max()<1e-4
    e11.evaluate(m,e11.take(ev['rare'],64),dev,Path(os.environ['OUT'])/'smoke'/str(m.seed)/arm/'rare_smoke.npz')
    return dict(suffix=suffix,init_off=err,future_rejected=True)
if __name__=='__main__':e11.run(sys.modules[__name__])
