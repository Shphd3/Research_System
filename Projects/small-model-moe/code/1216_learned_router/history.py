"""Can a random shared gate infer the function from other examples, with no address or clusters?"""
import argparse
import numpy as np
import torch
from torch.nn import functional as F

from engine import fit, launch
from panels import read, public_codes, ROOT, CODES, SEEDS, CASES, write_json, sha
from learn import RoutedBank, route_loss
from score import history_scores
from transfer import cross_loss, materialize


def config(kind='outer',experts=4,steps=96,lr=.08,top=0,frozen=False,**kw):
    return dict(kind=kind,experts=experts,steps=steps,lr=lr,top=top,frozen=frozen,**kw)


A1 = {'outer':config(), 'top2':config(top=2), 'frozen':config(frozen=True),
      'mean':config('mean'), 'mlp':config('mlp'), 'factor':config('factor')}
A2={ 'joint':config(pair='joint'), 'independent':config(pair='independent'),
     'joint8':config(experts=8,pair='joint'), 'outer8':config(experts=8),
     'slow':config(warm=True), 'joint_slow':config(pair='joint',warm=True)}
A3={'cross':config(cross=True),'detach':config(cross=True,detach=True),
    'inside':config(cross=True,inside=True),'cross8':config(experts=8,cross=True),
    'raw':config('mlp',cross=True),'fact':config('factor',cross=True)}
def dual(kind='mlp',balance=.1,**kw):
    return config(kind,dual=True,balance=balance,**kw)


A4={'raw0':dual(balance=0.,cross=True),'rawBal':dual(cross=True),
    'rawStop':dual(cross=True,detach=True),'outer0':dual('outer',0.,cross=True),
    'outerBal':dual('outer',cross=True),'pair0':dual('outer',0.,pair='joint'),
    'pairBal':dual('outer',pair='joint'),'rawPair':dual('mlp',pair='joint')}
A5={'rawPair':dual(pair='joint'), 'nobal':dual(balance=0.,pair='joint'),
    'ind':dual(pair='independent'),'single':dual(),
    'resid':dual(pair='joint',difference=True),'eight':dual(experts=8,pair='joint')}
A6={'resid':dual(pair='joint',difference=True),
    'ind':dual(pair='independent',difference=True),
    'nobal':dual(pair='joint',difference=True,balance=0.),
    'single':dual(difference=True),'top2':dual(difference=True,top=2),
    'raw':dual(pair='joint'),'eight':dual(pair='joint',difference=True,experts=8),
    'frozen':dual(pair='joint',difference=True,frozen=True),
    'mean':dual(kind='mean',pair='joint',difference=True)}
PLANS={'a1': A1, 'a2': A2,'a3':A3,'a4':A4,'a5':A5,'a6':A6,
       'other':{k:A6[k] for k in ('resid','ind')}}


class TwoHeads(torch.nn.Module):
    def __init__(self, router, difference=False):
        super().__init__()
        self.base=router
        self.difference=difference

    @staticmethod
    def combine(z):
        b=z[...,:1]
        return torch.cat((F.logsigmoid(b),F.logsigmoid(-b)+z[...,1:].log_softmax(-1)),dim=-1)

    def forward(self, x, y):
        return self.combine(self.base(x,y-x if self.difference else y))

    def leave_one_out(self, x, y):
        return self.combine(self.base.leave_one_out(x,y-x if self.difference else y))


def make(cfg):
    m=RoutedBank(8,cfg['experts'],cfg['kind'])
    if cfg.get('dual'):
        m.router=TwoHeads(m.router,cfg.get('difference',False))
    if cfg['frozen']:
        m.router.requires_grad_(False)
    if cfg.get('cross'):
        m.delta.requires_grad_(False)
    return m


def train_loss(m, cfg, x, y, t):
    nll=prediction_loss(m,cfg,x,y,t)
    if 'balance' not in cfg:
        return nll
    mass=m.router(x,y).softmax(-1)[:,1:].mean(0)
    q=mass/mass.sum().clamp_min(1.e-12)
    return nll,(q*(q.clamp_min(1.e-12)*len(q)).log()).sum()


def prediction_loss(m, cfg, x, y, t):
    if cfg.get('cross'):
        return cross_loss(m,x,y,cfg)
    scale=min(1.,.08+t/48.) if cfg.get('warm') else 1.
    if cfg.get('pair'):
        k=(t-1)%3+1
        order=[0,k]+[i for i in range(1,4) if i!=k]
        a=x[:,order].reshape(-1,2,8)
        b=y[:,order].reshape(-1,2,8)
        gate=m.router(a,b).reshape(len(x),2,-1).flip(1).reshape(len(a),-1)*scale
        if cfg['pair']=='independent':
            return route_loss(m.logits(a),b,gate).reshape(len(x),4)
        ll=F.logsigmoid(m.logits(a)*b.unsqueeze(2)).sum(-1)
        joint=-torch.logsumexp(gate.log_softmax(-1)+ll.sum(1),dim=1)
        return (joint[:,None].expand(-1,2)/2).reshape(len(x),4)
    gate=m.router.leave_one_out(x,y)*scale
    return route_loss(m.logits(x), y, gate, cfg['top'])


def process(task):
    stage, seed, case, init, specs=task
    torch.set_num_threads(1)
    smoke=stage.startswith('smoke')
    folder=ROOT /stage/f'{seed}_{case}_{init}'
    folder.mkdir()
    train=read(seed,case,'train')
    parent=sha(ROOT/'inputs'/f'{seed}_{case}_train.npz')
    public,loo=public_codes(**train)
    x=torch.tensor(CODES[loo],dtype=torch.float32)
    y=torch.tensor(CODES[train['y']],dtype=torch.float32)
    valid=(train['y']>=0)&(train['y']<256)
    assert np.array_equal(CODES[train['y']],y.numpy()) and valid.size==4096
    @torch.no_grad()
    def inspect(m):
        z=m.router(x,y)
        return dict(counts=torch.bincount(z.argmax(-1),minlength=z.size(-1)).tolist(),
                    conf=float(z.softmax(-1).amax(-1).mean()))
    models,info={},{}
    for name,cfg in specs.items():
        models[name],info[name]=fit(folder/name, cfg,seed+init*100000, parent,lambda:make(cfg),
                lambda m,t:train_loss(m,cfg,x,y,t),valid,inspect,smoke,
                (lambda m:materialize(m,x,y,cfg)) if cfg.get('cross') else None)
        with torch.no_grad():
            vals=[prediction_loss(models[name],{'pair':'joint'},x,y,t).mean().item() for t in range(1,4)]
            assert np.isfinite(vals).all()
            info[name]['select']=float(np.mean(vals))
    for e in set(c['experts'] for c in specs.values()):
        assert len({info[n]['expert_init'] for n,c in specs.items() if c['experts']==e})==1
    for kind,e in {(c['kind'],c['experts']) for c in specs.values()}:
        assert len({info[n]['initial'] for n,c in specs.items() if c['experts']==e and c['kind']==kind})==1
    row=dict(seed=seed,case=case,init=init,train=info)
    if smoke:
        print('exact restart',list(info),flush=True)
    else:
        held=[read(seed,case,p) for p in ('test','support','query')]
        results={}
        for name,cfg in specs.items():
            torch.manual_seed(seed+init*100000)
            initial=make(cfg).eval().router
            results[name]=history_scores(models[name],public,x,y,*held,initial,seed,folder/name/'eval.npz')
        row['results']=results
        print(seed,case,init,' '.join(f"{n}={m['new']['tail']:.3f}/{m['new']['route_coverage']}" for n,m in results.items()),flush=True)
    write_json(folder/'metrics.json',row)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['dev','smoke','confirm'])
    p.add_argument('stage')
    p.add_argument('--plan',choices=PLANS,default='a1')
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--inits',type=int,default=1)
    args=p.parse_args()
    assert (args.phase=='smoke')==args.stage.startswith('smoke')
    keys=[(521601,'rewire',0)] if args.phase=='smoke' else [
        (seed,case,i) for seed in SEEDS[args.phase] for case in args.cases for i in range(args.inits)]
    launch(args.stage,keys,PLANS[args.plan],process,workers=args.workers)


if __name__=='__main__':
    main()
