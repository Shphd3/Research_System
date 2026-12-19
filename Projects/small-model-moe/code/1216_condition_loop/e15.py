"""E15. Only restrict four record receivers in round one. All queries stay causal."""
from common import *
import e11
import e13
from e11 import Model,tensor,sched
from e15data import seeds,arms,raw,inputs,CODE
from e11_rounds import transfer
from crossed import cross
end=8192
milestones=[1024,4096,8192]
def mask_for(arm):
    assert arm in arms
    if arm=='J':return {}
    if arm in ('Rec','ZeroRec'):return {int(c):[int(c)-5,int(c)-3] for c in CODE}
    if arm=='Pad':return {int(c):[int(c)-4,int(c)-1] for c in CODE}
    return {int(c):list(range(int(c)-6,int(c)+1)) for c in CODE}
def validate(mask,arm):
    assert not mask.triu(1).any() and mask.any(-1).all()
    default=torch.ones_like(mask,dtype=torch.bool).tril()
    for i,v in mask_for(arm).items():
        default[0,0,0,i]=False
        default[0,0,0,i,v]=True
    assert torch.equal(default,mask)
class Reader(e13.FixedMask):
    def __init__(self,seed,arm):
        Model.__init__(self,seed,'J')
        self.arm=arm;self.seed=seed
        self.register_buffer('reading',self.causal.repeat(4,1,1,1,1),persistent=False)
        self.set_role(arm)
        validate(self.reading,arm)
    def set_role(self,arm):
        self.reading.copy_(self.causal.expand_as(self.reading))
        for i,allowed in mask_for(arm).items():
            self.reading[0,0,0,i]=False
            self.reading[0,0,0,i,allowed]=True
def factory(seed,arm):return Reader(seed,arm)
@torch.no_grad()
def controls(m,tr,ev,arm,dev):
    x=tensor(ev['rare']['x'][:64],dev)
    standard=Model(m.seed,'J').to(dev)
    z=factory(m.seed,arm).to(dev)
    assert z.digest()==standard.digest()
    if arm in ('J','Rec','ZeroRec'):
        old=e13.factory(m.seed,'J' if arm=='J' else 'Rec').to(dev)
        assert torch.equal(z.reading,old.reading)
    p=z(x)
    z.set_role('J')
    delta=(z(x)-standard(x)).abs().max().item()
    assert delta<1e-4
    z.set_role(arm)
    assert (z(x)-p).abs().max()<1.e-5
    corrupt=z.reading.clone()
    corrupt[0,0,0,CODE[0],44]=True
    try:validate(corrupt,arm)
    except AssertionError:pass
    else:raise AssertionError('future word not blocked')
    change=x.clone();change[:,40:]=x[:,40:].roll(4,0)
    _,a=m(x,True);_,b=m(change,True)
    err=max(float((s[:,:40]-t[:,:40]).abs().max()) for s,t in zip(a,b))
    assert err<1.e-4
    if arm!='J':
        change=x.clone();change[:,2]=x[:,2].roll(16,0)
        _,c=m(change,True)
        assert (c[1][:,CODE[1:]]-a[1][:,CODE[1:]]).abs().max()<1.e-4
    e11.evaluate(m,e11.take(ev['rare'],64),dev,Path(os.environ['OUT'])/'smoke'/str(m.seed)/arm/'rare_smoke.npz')
    return dict(suffix=err,init_off=delta,future_rejected=True)
def run():
    stage=sys.argv[1];smoke=stage=='smoke'
    dev=setup()
    if not smoke:
        g=jload(Path(__file__).with_name('gate.json'))
        assert stage=='confirm' and g['ready'] and g['fixed'] and g['arms']==arms
    group=seeds['dev'] if smoke else seeds['confirm'][int(os.environ['GPU_ID'])::4]
    root=Path(os.environ['OUT'])/stage
    for seed in group:
        d=root/str(seed)
        mat=raw(seed,stage)
        init=[e11.train(d/arm,mat,seed,arm,dev,smoke,sys.modules[__name__]) for arm in arms]
        assert len(set(init))==1
        loc=d/'Rec'
        tr,ev,cs=inputs(mat,'Rec',seed)
        model=factory(seed,'Rec')
        ck=torch.load(loc/('s8.pt' if smoke else 's8192.pt'),map_location='cpu',weights_only=False)
        assert ck['input_sha']==cs
        model.load_state_dict(ck['model'])
        assert model.digest()==jload(loc/'done.json')['final']
        transfer(model.to(dev),ev,tr,seed,dev,loc,quick=smoke)
        cross(model,ev,tr,seed,dev,loc,quick=smoke)
        print('SCOPE',seed,'complete',flush=True)
    print('DONE',stage,os.environ.get('GPU_ID','0'),group,flush=True)
if __name__=='__main__':run()
