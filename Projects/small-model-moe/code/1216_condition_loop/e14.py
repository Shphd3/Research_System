"""Return to the full joint task. Queries share a word identity but can update separately."""
from common import *
import e11
from e11 import sched,Model,tensor
from e12 import QueryWord,RoleKey
from e14data import seeds,arms,raw,inputs
end=8192
milestones=[1024,4096,8192]
def factory(seed,arm):
    base=Model(seed,'J')
    if arm in ('JU','ZU'):
        base.tok_emb=QueryWord(base.tok_emb,seed,base.cfg.init_std,False)
    if arm in ('JK','ZK','JS'):
        base.layer.w_k=RoleKey(base.layer.w_k,38 if arm=='JS' else 37)
    if arm=='JV':
        base.layer.w_v=RoleKey(base.layer.w_v,37)
    delta=0 if arm in ['J','Zero'] else (1536 if arm in ('JU','ZU') else 9216)
    assert sum(p.numel() for p in base.parameters())==92256+delta
    base.arm=arm
    base.seed=seed
    return base
@torch.no_grad()
def controls(m,tr,ev,arm,dev):
    x=tensor(ev['rare']['x'][:64],dev)
    z=factory(m.seed,arm).to(dev)
    ordinary=factory(m.seed,'J').to(dev)
    control=ordinary(x)
    new=z(x)
    err=(new-control).abs().max().item()
    assert err<1e-4,(arm,err)
    off=0.
    if arm not in ('J','Zero'):
        def which(u):
            if arm in ('JU','ZU'):return u.tok_emb
            if arm=='JV':return u.layer.w_v
            return u.layer.w_k
        which(z).on=False
        off=float((z(x)-control).abs().max())
        assert off<1e-4
        on=m(x)
        which(m).on=False
        assert (on-m(x)).abs().max()>1e-7
        which(m).on=True
        assert (m(x)-on).abs().max()<1e-5
    assert new.shape==(64,71) and len(m.layers())==4 and len({id(b) for b in m.layers()})==1
    u=m.layer.ln_a(m.tok_emb(x)+m.pos_emb(m.positions))
    assert all(w(u).unsqueeze(1).shape==(64,1,45,96) for w in [m.layer.w_q,m.layer.w_k,m.layer.w_v])
    ans=e11.evaluate(m,e11.take(ev['rare'],64),dev,Path(os.environ['OUT'])/'smoke'/str(m.seed)/arm/'rare_smoke.npz')
    assert 'G' in ans
    return dict(initial_error=err,off_error=off)
if __name__=='__main__':e11.run(sys.modules[__name__])
