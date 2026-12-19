"""Train a prefix-only gate using prediction loss, never rule IDs or warehouse groups."""
import argparse
import numpy as np
import torch
from engine import fit, launch
from panels import read, public_codes, ROOT, CODES, write_json, sha
from prefix_data import PSEEDS, PANELS
from prefix_bank import PrefixBank
from stability_data import CPANELS, CSEEDS
from learn import route_loss
from score import operator, summarize, permute_tail, nll_by_address


def config(kind='linear',split=True,balance=.1,experts=4,steps=96,lr=.08,top=0,frozen=False,**kw):
    return dict(kind=kind,split=split,balance=balance,experts=experts,steps=steps,
                lr=lr,top=top,frozen=frozen,**kw)


B1 = {'split':config(), 'nobal':config(balance=0.), 'flat':config(split=False),
      'soft':config(split=False,balance=0.), 'top2':config(split=False,top=2),
      'mlp':config('mlp'),'frozen':config(frozen=True)}
B2 = {'bias':config(bias=6.), 'less':config(bias=3.),
      'posterior':config(post=True), 'both':config(bias=6.,post=True),
      'nobal':config(bias=6.,balance=0.), 'flat':config(bias=6.,post=True,split=False)}
def calibrated(balance=0.,power=1.,**kw):
    return config(balance=balance,calibration=power,**kw)


B3={'prior':calibrated(), 'balance':calibrated(.1), 'flat':calibrated(split=False),
    'eight':calibrated(experts=8), 'strong':calibrated(power=2.), 'mlp':calibrated(kind='mlp')}
B4={'strong':calibrated(power=2.), 'nobal':config(balance=0.),'prior':calibrated(),
    'flat':calibrated(power=2.,split=False), 'soft':config(balance=0.,split=False),
    'top2':config(split=False,balance=0.,top=2), 'sparse':calibrated(power=2.,split=False,top=2),
    'frozen':calibrated(power=2.,frozen=True), 'eight':calibrated(power=2.,experts=8),
    'mlp':calibrated(power=2.,kind='mlp')}
PLANS={'b1':B1, 'b2':B2, 'b3':B3, 'b4':B4, 'keys':{k:B4[k] for k in ('strong','nobal')}}


def calibrate(spec,loo,observed):
    if not spec.get('calibration'):
        return spec
    count=int((loo==observed).sum())
    shift=np.log((count+.5)/(loo.size-count+.5))*spec['calibration']
    if not spec['split']:
        shift+=np.log(spec['experts'])
    return dict(spec,bias=float(shift))


C1={'slow4':calibrated(power=2.,scale=.25),'slow2':calibrated(power=2.,scale=.5),
    'warm24':calibrated(power=2.,warmup=24),
    'decay':calibrated(power=2.,balance=.0002,penalty=2),
    'decay5':calibrated(power=2.,balance=.001,penalty=2),
    'sparseW':calibrated(power=2.,balance=.0002,penalty=1)}
PLANS['c1']=C1
PLANS['c2']={key:calibrated(power=2.,features=key) for key in
             ('moment','deep','center','diff','binary','uncentered')}


PLANS['c3']={'strong':calibrated(power=2.,features='center'),
             'original':calibrated(power=2.), 'nobal':config(balance=0.,features='center'),
             'flat':calibrated(split=False,power=2.,features='center'),
             'soft':config(split=False,balance=0.)}


def learn_inputs(cfg,h,x,y):
    mode=cfg.get('features')
    if not mode:
        return cfg
    h=h.double()
    x=x[:,0].double()
    err=y[:,0].double()-x
    weight=err.square().sum(1)
    if mode=='binary':
        weight=(weight>0).double()
    mu=weight@h/weight.sum().clamp_min(1)
    if mode=='uncentered':
        mu=torch.zeros_like(mu)
    eye=torch.eye(h.size(1),dtype=h.dtype)
    if mode=='center':
        return dict(cfg,center=mu.float().tolist(),projection=eye.float().tolist())
    # Starting at zero, one full-batch gradient step on half squared prediction error.
    target=err if mode=='diff' else (x[:,:,None]*err[:,None,:]).flatten(1)
    g=(h-mu).T@target/len(h)
    projection=g@g.T
    if mode=='deep':
        projection=projection@projection
    a=.1*eye+projection*(h.size(1)**.5/projection.norm().clamp_min(1e-15))
    return dict(cfg,center=mu.float().tolist(),projection=a.float().tolist())


class Offset(torch.nn.Module):
    # Fixed intercept outside the learned model. Preserve matched random weights.
    def __init__(self,head,shift,scale=1.,center=None,projection=None):
        super().__init__()
        self.register_parameter("weight",head.weight)
        self.register_parameter("bias",head.bias)
        self.shift=shift
        self.scale=scale
        if center is not None:
            self.register_buffer('center',torch.tensor(center,dtype=head.weight.dtype),persistent=False)
            self.register_buffer('projection',torch.tensor(projection,dtype=head.weight.dtype),persistent=False)

    def forward(self,h):
        z=torch.nn.functional.linear(h,self.weight,self.bias)
        sub=z[:,1:]
        if hasattr(self,'projection'):
            sub=torch.nn.functional.linear((h-self.center)@self.projection,self.weight[1:],self.bias[1:])
        return torch.cat([z[:,:1]+self.shift,self.scale*sub],1)


def make(cfg):
    m=PrefixBank(8,cfg['experts'],16,cfg['kind'],cfg['split'])
    if cfg.get('bias') or cfg.get('center') is not None:
        m.router.head=Offset(m.router.head,cfg.get('bias',0.),cfg.get('scale',1.),
                             cfg.get('center'),cfg.get('projection'))
    if cfg['frozen']:
        m.router.requires_grad_(False)
    return m


def as_float(a):
    return torch.tensor(a,dtype=torch.float32)


def objective(m,cfg,h,x,y,t):
    if cfg.get('warmup'):
        m.router.head.scale=min(1.,t/cfg['warmup'])
    logits,z=m(h,x)
    nll=route_loss(logits,y,z,top=cfg['top'])
    if cfg.get('penalty'):
        return nll,m.router.head.weight[1:].abs().pow(cfg['penalty']).sum()
    if cfg.get('post'):
        with torch.no_grad():
            ll=torch.nn.functional.logsigmoid(logits[:,0]*y).sum(-1)
            weight=(z+ll).softmax(-1)[:,1:].sum(1,keepdim=True)
        mass=(z[:,1:].softmax(1)*weight).mean(0)
    else:
        mass=z.softmax(-1)[:,1:].mean(0)
    q=mass/mass.sum().clamp_min(1.e-12)
    return nll,(q*(q.clamp_min(1.e-12)*len(q)).log()).sum()


@torch.no_grad()
def evaluate(model,public,test,initial,seed,case,save):
    outputs,logits=operator(model,public)
    h=as_float(test['h'])
    z=model.router(h)
    new=z.argmax(1).numpy()
    r=test['g']>0
    reset=initial(h)
    results={'new':summarize(new,outputs,test,True),
             'reset':summarize(reset.argmax(1).numpy(),outputs,test),
             'shuffle':summarize(permute_tail(new,test,seed),outputs,test)}
    extra={}
    if case!='random_key':
        for kind in ('swap','style'):
            val=model.router(as_float(test[kind]))
            route=val.argmax(1).numpy()
            results[kind]=summarize(route,outputs,test)
            results[kind]['switch']=float((route[r]!=new[r]).mean())
            extra[kind]=val.numpy()
            if kind=='swap':
                g=test['switch_g']
                target=test['table'][g[:,None],test['base'][test['j']]]
                results['new_rule']=summarize(route,outputs,dict(test,g=g,y=target))
    results['new']['nll'],results['new']['normal_nll']=nll_by_address(new,logits,test)
    results['new']['public_exact']=float((public==test['base']).mean())
    if save:
        np.savez(save,public=public,pred=outputs,new=new,logits=logits,
                 initial=reset.numpy(),final=z.numpy(),**extra)
    return results


def process(task):
    stage, seed, case, init, specs=task
    source='robust_inputs' if 'original' in specs else 'prefix_inputs'
    torch.set_num_threads(1)
    smoke=stage.startswith('smoke')
    folder=ROOT /stage/f'{seed}_{case}_{init}'
    folder.mkdir()
    train=read(seed,case,'train',source)
    assert set(train)=={'j','h','y'} and len(np.unique(train['h'],axis=0))==4096
    parent=sha(ROOT/source/f'{seed}_{case}_train.npz')
    public,loo=public_codes(train['j'],train['y'])
    specs={k:calibrate(v,loo,train['y']) for k,v in specs.items()}
    x=as_float(CODES[loo])
    y=as_float(CODES[train['y']])
    h=as_float(train['h'])
    specs={k:learn_inputs(v,h,x,y) for k,v in specs.items()}
    valid=(train['y']>=0)&(train['y']<256)
    assert valid.shape==(4096,1)
    @torch.no_grad()
    def inspect(m):
        z=m.router(h)
        stats=dict(counts=torch.bincount(z.argmax(-1),minlength=z.size(-1)).tolist(),
                   conf=float(z.softmax(-1).amax(-1).mean()))
        if name in ('strong','nobal','prior','flat','soft','original'):
            ll=torch.nn.functional.logsigmoid(m.logits(x)[:,0]*y).sum(-1)
            prob=(z+ll).softmax(-1)[:,1:].sum(1)
            diff=(x[:,0]!=y[:,0]).any(1)
            stats.update(error_mass=float(prob[diff].sum()),default_mass=float(prob[~diff].sum()),
                         public_rate=float(z.softmax(-1)[:,0].mean()))
            if name in ('strong','nobal'):
                frames.append([v.detach().numpy().copy() for v in m.state_dict().values()])
        return stats
    models,info={},{}
    for name,cfg in specs.items():
        frames=[]
        models[name],info[name]=fit(folder/name,cfg,seed+init*100000,parent,lambda:make(cfg),
                lambda m,t:objective(m,cfg,h,x,y,t),valid,inspect,smoke)
        if frames:
            assert len(frames)==len(info[name]['trace'])
            np.savez(folder/name/'frames.npz',steps=list(info[name]['trace']),
                     **{k:np.stack(a) for k,a in zip(models[name].state_dict(),zip(*frames))})
        with torch.no_grad():
            logits,z=models[name](h,x)
            loss=route_loss(logits,y,z,top=cfg['top']).mean().item()
            assert np.isfinite(loss)
            info[name]['select']=loss
    for e in set(c['experts'] for c in specs.values()):
        assert len({info[n]['expert_init'] for n,c in specs.items() if c['experts']==e})==1
    for kind,e in {(c['kind'],c['experts']) for c in specs.values()}:
        assert len({info[n]['initial'] for n,c in specs.items() if c['experts']==e and c['kind']==kind})==1
    row=dict(seed=seed,case=case,init=init,train=info)
    if smoke:
        print('exact restart',list(info),flush=True)
    else:
        test=read(seed,case,'test',source)
        results={}
        for name,cfg in specs.items():
            torch.manual_seed(seed+init*100000)
            initial=make(cfg).eval().router
            results[name]=evaluate(models[name],public,test,initial,seed,case,folder/name/'eval.npz')
        row['results']=results
        print(seed,case,init,' '.join(f"{n}={m['new']['tail']:.3f}/{m['new']['route_coverage']}" for n,m in results.items()),flush=True)
    write_json(folder/'metrics.json',row)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['dev','smoke','confirm'])
    p.add_argument('stage')
    p.add_argument('--plan',choices=PLANS,default='b1')
    p.add_argument('--cases',nargs='+',choices=sorted(set(CPANELS+PANELS)),default=['rewire'])
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--inits',type=int,default=1)
    args=p.parse_args()
    assert (args.phase=='smoke')==args.stage.startswith('smoke')
    robust=args.plan=='c3'
    panel,seeds,source=(CPANELS,CSEEDS,'robust_inputs') if robust else (PANELS,PSEEDS,'prefix_inputs')
    assert set(args.cases)<=set(panel)
    keys=[(seeds['dev'][0],'rewire',0)] if args.phase=='smoke' else [
        (seed,case,i) for seed in seeds[args.phase] for case in args.cases for i in range(args.inits)]
    launch(args.stage,keys,PLANS[args.plan],process,source=source,workers=args.workers)


if __name__=='__main__':
    main()

