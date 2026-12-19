"""Count multiply-adds on the executed graph; separate selected and dense-masked computation."""
import math,sys
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from util import *
from transfer import create
from real_results import dump

class Count(TorchDispatchMode):
    def __init__(self):
        self.ops={}
    def __torch_dispatch__(self,fn,types,args=(),kwargs=None):
        res=fn(*args,**(kwargs or {}))
        name=str(fn).split('.')[1]
        n=0
        if name in ('mm','addmm','bmm','baddbmm'):
            a,b=args[:2] if name in ('mm','bmm') else args[1:3]
            n=res.numel()*a.shape[-1]
        elif name in ('mv','addmv'):
            a=args[0] if name=='mv' else args[1]
            n=a.numel()
        elif name=='convolution':
            n=res.numel()*args[1][0].numel()
        elif name=='convolution_backward':
            outputs=args[-1]
            n=args[0].numel()*args[2][0].numel()*(int(outputs[0])+int(outputs[1]))
        elif name.startswith('_scaled_dot_product_flash_attention_for_cpu'):
            # self-attention. Count only q*k and scores*v on allowed elements, not recomputation.
            bw='backward' in name
            q=args[1] if bw else args[0]
            l=q.size(-2)
            n=q.numel()*(l+1)*(2 if bw else 1)
        elif any(z in name for z in ('attention','_gemm','matmul','_linear','conv2','einsum')):
            raise RuntimeError('Unexpected fused operation '+name)
        if n:self.ops[name]=self.ops.get(name,0)+n
        return res
    @property
    def total(self):return sum(self.ops.values())

def main_cost(arch):
    torch.manual_seed(202611)
    model=create(**arch)
    n=sum(p.numel() for p in model.parameters())
    align=arch['arm'].startswith('risk_all_') and arch['arm'].split('_',3)[3].startswith('matchup_')
    batch=(64 if arch['span']==35 else 32) if align else 1
    x=torch.randint(1,arch['vocab'],(batch,arch['span']))
    t=x.shape[1]
    y=x.roll(-1,1)
    model.train()
    with Count() as f:
        identifier=arch['arm']
        if align:
            from align_loss import parse,components
            cfg=parse(identifier.split('_',3)[3])
            per,guide=components(model,x,y,cfg)
            loss=per.mean()+cfg['coefficient']*guide
        elif identifier.startswith('risk_all_') and identifier.split('_',3)[3].startswith('coach_'):
            from coach import parse,components
            cfg=parse(identifier.split('_',3)[3])
            per,guide=components(model,x,y,cfg)
            loss=per.mean()+sum(guide[k]*cfg[k] for k in ('router','expert'))
        else:loss=-model.target(model.predict(x),x,y).mean()
        if getattr(model,'fair_aux',None) is not None:loss=loss+.01*model.fair_aux
        if getattr(model,'forecast_aux',None) is not None:loss=loss+model.forecast_coef*model.forecast_aux
    with Count() as b:
        loss.backward()
    if hasattr(model,'spectrum_cfg'):
        from gradient_spectrum import apply
        with Count() as extra:apply(model)
    assert torch.isfinite(loss) and 'mm' in f.ops and 'mm' in b.ops
    flash={k:v for k,v in f.ops.items() if k.startswith('_scaled_dot')}
    assert len(flash)==1 and sum(flash.values())==batch*model.layers*model.dim*t*(t+1)
    t*=batch
    dim=model.dim
    if hasattr(model,'intra_extra_ffns'):
        unused=sum(3*h.hidden_dim*dim for h in model.intra_extra_ffns)
    elif getattr(model,'intra_budget',None)=='total':
        unused=sum(3*model.blocks[j].ffn.hidden_dim*dim//2 for j in model.intra_layers)
    else:unused=0
    route=sum(p.numel() for module in getattr(model,'intra_routers',[]) for p in module.parameters())
    route+=sum(p.numel() for module in (getattr(model,'intra_refiners',None) or []) for p in module.parameters())
    route+=sum(p.numel() for module in getattr(model,'intra_forecasters',[]) for p in module.parameters())
    # Straight-through correction requires the hidden product for each unchosen slice
    # (W_up and W_gate) plus the pullback of W_down, at least 3*d*h_extra.
    # Training still uses the full masked implementation, as separately counted.
    surrogate=unused if getattr(model,'decision_style','').endswith(('st25','st100')) else 0
    # Within each active growth step: x*dx, g*dg, and the two cross-covariance updates.
    overhead=sum(2*4*(r.in_features+dim) for r in model.intra_routers) if hasattr(model,'birth_step') else 0
    raw=dict(arm=arch['arm'],total=n,active=n-unused,dim=dim,vocab=arch['vocab'],layers=model.layers,
             span=t,layer_router=route,masked_mac=f.total/t,masked_train_mac=(f.total+b.total)/t,
             active_mac=f.total/t-unused,active_train_mac=(f.total+b.total)/t-3*unused+surrogate,
             surrogate_train_mac=surrogate,
             growth_mac_per_live_step_per_token=overhead)
    if hasattr(model,'spectrum_cfg'):
        # Small E x E products are shared by the entire update. Count at the actual full-batch size.
        raw['spectrum_mac_per_update']=extra.total
        inc=extra.total/((64 if arch['span']==35 else 32)*arch['span'])
        raw['active_train_mac']+=inc
        raw['masked_train_mac']+=inc
    if align:
        base,_=main_cost(dict(arch,arm='risk_all_10_'+cfg['arm']))
        raw['alignment_overhead_mac']=raw['masked_train_mac']-base['masked_train_mac']
        raw['masked_mac']=base['masked_mac']
        raw['active_mac']=base['active_mac']
    return raw,dict(forward=f.ops,backward=b.ops,arch=arch,accounting_batch=batch)

def count_stage(stage,choice=None):
    home=ROOT/'remote'/stage
    spec=json.load(open(home/'release'/(stage+'.json')))
    paths=home/'results/train'
    arms=sum(spec['queues'],[])
    seeds=spec['seeds']
    costs=[];proof={}
    if choice:arms=choice
    for arm in arms:
        lookup=[paths/f's{s}_{arm}'/'metrics.json' for s in seeds]
        runs=[json.load(open(f)) for f in lookup]
        c,detail=main_cost(runs[0]['model'])
        assert all(r['model']==runs[0]['model'] and r['params']==c['total'] and r['budget']==runs[0]['budget'] for r in runs)
        observe=[]
        for r in runs:
            w=0
            if 'growth' in r:
                events=r['growth']['events']
                if any(len(t)<2 for t in events):w=1.
                else:w=max(t[-1]['step'] for t in events)/r['updates']
            observe.append(w)
        extra=c['growth_mac_per_live_step_per_token']*np.mean(observe)
        act=2*(c['active_train_mac']+extra)
        done=2*(c['masked_train_mac']+extra)
        c.update(seeds=len(runs),targets=runs[0]['budget'],growth_fraction=np.mean(observe),
                 train_seconds=np.mean([r['train_seconds'] for r in runs]),
                 wall_seconds=np.mean([r['wall_seconds'] for r in runs]),
                 peak_GB=max(r['peak_GB'] for r in runs),gpu=runs[0]['gpu'],
                 selected_train_FLOP_per_token=act,masked_train_FLOP_per_token=done,
                 selected_train_PFLOP=act*runs[0]['budget']/1.e15,
                 masked_train_PFLOP=done*runs[0]['budget']/1.e15)
        costs.append(c);proof[arm]=detail
    return costs,proof
def run(stage):
    dst=ROOT/(stage+'_cost');dst.mkdir()
    shutil.copy(HERE/'work_budget.py',dst)
    costs,proof=count_stage(stage)
    dump(dst/'budget.csv',costs)
    save(dst/'graph.json',proof)
    seal(dst,dict(stage=stage,train=sha(ROOT/'remote'/stage/'results/train/manifest.json'),torch=str(torch.__version__)))
if __name__=='__main__':run(sys.argv[1])

