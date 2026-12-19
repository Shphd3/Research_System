"""Frozen readout of a position-restricted R4. The training mask persists in hybrid calls."""
from common import *
from e13 import inputs,raw,factory
from e11_rounds import transfer
from crossed import cross
from e11 import take
@torch.no_grad()
def examine(model,ev,seed,dev,loc,quick=False):
    d=ev['rare']
    if quick:d=take(d,64)
    u=torch.as_tensor(d['x'],device=dev).long()
    res=dict(gold=d['y'],table=d['table'])
    for role in ['Both','Rec','Ask','J']:
        model.set_role(role)
        pred=torch.cat([model(x) for x in u.split(384)],0)
        assert torch.isfinite(pred).all()
        res[role]=pred.argmax(-1).cpu().numpy().astype('i2')
    model.set_role('Both')
    np.savez_compressed(loc/'withdraw.npz',**res)
    print('REMOVE',seed,*(round(float((res[k]==d['y']).mean()),6) for k in ['Both','Rec','Ask','J']),flush=True)
def run():
    dev=setup()
    root=Path(os.environ['OUT']);rank=int(os.environ['GPU_ID'])
    gate=jload(Path(__file__).with_name('gate.json'))
    for group in gate['sources']:
        parent=Path(group['src'])
        for seed in group['seeds'][rank::4]:
            mat=raw(seed,group['stage'])
            assert group['arms']==['Both']
            arm='Both'
            dr=parent/group['stage']/str(seed)/arm
            loc=root/group['stage']/str(seed)/arm;loc.mkdir(parents=True)
            tr,ev,sha0=inputs(mat,arm,seed)
            m=factory(seed,arm)
            ck=dr/'s8192.pt'
            assert sha(ck)==group['sha'][str(seed)+'/'+arm]
            s=torch.load(ck,map_location='cpu',weights_only=False)
            assert s['input_sha']==sha0
            m.load_state_dict(s['model'])
            assert m.digest()==jload(dr/'done.json')['final']
            examine(m.to(dev),ev,seed,dev,loc)
            transfer(m,ev,tr,seed,dev,loc)
            cross(m,ev,tr,seed,dev,loc)
    print('DONE swap',rank,flush=True)
if __name__=='__main__':run()
