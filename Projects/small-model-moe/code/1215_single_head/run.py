"""E02. One process owns one complete world at a time; no batch is sharded."""
import os, sys, json, time, itertools, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

# The snapshot includes these five unmodified E01 files.
sys.path.append(str(Path(__file__).resolve().parent.parent/'1215_attention_update_allocation'))
import tiny
tiny.HEADS = 1
from tiny import objective
from world import World, MIX, REPLAY, WARM, BATCH, ANSWER, TARGETS, TOWNS, JOBS, IDX
from synthetic import adam, init, evaluate, warm, setup, ADAM, SGD, TOKEN
from telemetry import Events, check_events, save_state, write_json, store_rng
from split import check_math

BLOCKS = 'qkvo'
CHECK = (1, 16, 32, 64, 128)
device = os.getenv('DEVICE','cuda')
rank = int(os.getenv('GPU_ID', '0'))
root = Path(os.environ['OUT'])
if device == 'cuda':
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')


def read(p):
    return json.loads(p.read_text())


def model_at(w, folder):
    s = torch.load(folder/'final.pt', map_location=device, weights_only=True)
    assert s['seed']==w.seed and s['step']==MIX
    m=init(w.seed,device)
    m.load_state_dict(s['model'])
    return m


def run_steps(m,w,folder,lr,steps,offset,branch=False,smoke=False):
    folder.mkdir(parents=True,exist_ok=False)
    ev=Events(folder)
    params=[p for p in m.parameters() if p.requires_grad]
    if branch:
        assert len(params)==1 and params[0] is m.adapter.D
        opt=torch.optim.SGD(params,lr=lr)
    else:
        opt=adam(params,lr,device)
    curve={'0':evaluate(m,w)}
    start=time.monotonic()
    for j,idx in enumerate(w.stream[offset:offset+steps],1):
        ids=w.bank[idx]
        opt.zero_grad(set_to_none=True)
        gate=m.adapter.lookup[idx] if branch else None
        logits=m(ids[:,:-1],gate)
        loss=objective(logits,ids)
        loss.backward()
        opt.step()
        if j==1:
            assert ids[:,1:].numel()==TOKEN==896
        if j==1 or j%16==0 or j==steps:
            ev.log(j,j*TOKEN,TOKEN,loss.item(),lr)
        if j==steps or (j in CHECK if branch else j%64==0):
            curve[str(j)]=evaluate(m,w,by_cell=(j==steps))
    ev.close()
    state=dict(seed=w.seed,step=steps,tokens=TOKEN*steps,opt=opt.state_dict(),rng=store_rng(device),
               stream_offset=offset,heads=1,lr=lr)
    if branch:
        state.update(D=m.adapter.D.detach(),block=m.adapter.which,mode=m.adapter.mode,
                     lookup=m.adapter.lookup,base='mix')
    else:
        state.update(model=m.state_dict())
    save_state(folder/'final.pt',state)
    write_json(folder/'result.json',dict(seed=w.seed,lr=lr,step=steps,tokens=TOKEN*steps,
                train_loss=loss.item(),elapsed=time.monotonic()-start,curve=curve,
                events=check_events(folder,steps,TOKEN*steps)))
    return curve[str(steps)]


def routes(w,mode):
    pairs=np.array(list(itertools.combinations(range(4),2)))
    if mode=='random':
        draw=np.random.default_rng(w.seed+3000).integers(0,6,192)
        table=pairs[draw]
    else:
        assign=np.empty(16,int)
        assign[np.random.default_rng(w.seed+2000).permutation(16)]=np.arange(16)%6
        table=pairs[assign[np.arange(192)%16]]
        table[w.rare]=pairs[5-assign[w.rare%16]]
        for z in w.rare:
            assert not set(table[z]).intersection(pairs[assign[z%16]])
    # Only the two prefix words are decoded. No future token enters the lookup.
    inv=torch.zeros((len(IDX),len(IDX)),device=device,dtype=torch.long)
    for i,t in enumerate(TOWNS):
        for j,r in enumerate(JOBS):
            inv[IDX[t],IDX[r]]=16*i+j
    cells=inv[w.bank[:,2],w.bank[:,5]]
    assert torch.equal(cells,torch.arange(192,device=device).repeat_interleave(4))
    return torch.tensor(table,device=device,dtype=torch.long)[cells]


def span(k):
    return slice(ANSWER if k in 'qo' else 5, ANSWER+1)


class Increment(torch.nn.Module):
    def __init__(self,w,k,mode):
        super().__init__()
        self.which,self.mode=k,mode
        self.lookup=routes(w,mode)
        self.D=torch.nn.Parameter(torch.zeros(4 if mode in ('split','random') else 1,96,96,device=device))
        self.gates=None

    def forward(self,x,frozen=None):
        s=span(self.which)
        if len(self.D)==1:
            z=F.linear(x[:,s],self.D[0])
        else:
            ids=self.lookup if frozen is None else frozen
            d=(self.D.index_select(0,ids[:,0])+self.D.index_select(0,ids[:,1]))*.5
            z=torch.bmm(x[:,s],d.transpose(1,2))
        return F.pad(z,(0,0,s.start,x.size(1)-s.stop))


def branch(m,w,folder,k,mode,lr,steps=REPLAY):
    # evaluate() in E01 expects general-purpose gate telemetry for its own adapters.
    # Use its unmodified evaluator through a view that hides that interface.
    m.requires_grad_(False)
    m.adapter=Increment(w,k,mode)
    model=View(m)
    scale={'shared':1,'half':.5,'split':2,'random':2}[mode]
    arm=folder/(k+'_'+mode+'_'+str(lr))
    result=run_steps(model,w,arm,lr*scale,steps,WARM+MIX,True)
    m.adapter=None
    return result


class View(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model

    @property
    def adapter(self):
        return self.model.adapter if torch.is_grad_enabled() else None

    def forward(self,*args,**kwargs):
        return self.model(*args,**kwargs)


def train_dense(w,folder,lrs):
    base=warm(w,folder/'warm')
    summary={}
    for lr in lrs:
        m=copy.deepcopy(base)
        metrics=run_steps(m,w,folder/('mix'+str(lr)),lr,MIX,WARM)
        summary[str(lr)]={k:metrics[k] for k in ('tail','old_acc','macro_acc')}
        print('mixed',w.seed,lr,summary[str(lr)],flush=True)
    write_json(folder/'dense.json',summary)
    return base,m


def analyze(w,folder,base,m,rates=None):
    from diagnose import decompose
    dirs={k:setup(base,w,k) for k in BLOCKS}
    decompose(m,w,dirs,folder)
    measures={}
    for k in BLOCKS:
        for lr in (SGD if rates is None else [rates[k]]):
            for mode in (['shared'] if rates is None else ['shared','split','half','random']):
                val=branch(m,w,folder,k,mode,lr)
                measures[k+'_'+mode+'_'+str(lr)]={n:val[n] for n in ('old','tail','old_acc','macro_acc')}
        print('branches',w.seed,k,flush=True)
    write_json(folder/'arms.json',measures)


def pick(values,key):
    good=[(float(np.mean([s[key] for s in rows])),lr) for lr,rows in values.items()
          if np.mean([s['old_acc'] for s in rows])>=.95]
    if not good:
        raise RuntimeError('no qualified development setting')
    return min(good)[1]


def choose(stage):
    roots=[root/str(2026121501+i) for i in range(4)]
    if stage=='choose_mix':
        lists=[read(p/'dense.json') for p in roots]
        lr=pick({r:[d[str(r)] for d in lists] for r in ADAM},'tail')
        valid=sum(d[str(lr)]['old_acc']>=.95 and d[str(lr)]['macro_acc']>=.7 for d in lists)
        write_json(root/'mix.json',dict(lr=lr,valid=valid))
        print('mix selection',lr,valid)
    else:
        lists=[read(p/'arms.json') for p in roots]
        rates={k:pick({r:[d[k+'_shared_'+str(r)] for d in lists] for r in SGD},'old') for k in BLOCKS}
        write_json(root/'rates.json',rates)
        print('shared rates',rates)
        if read(root/'mix.json')['valid']<3:
            (root/'DEV_ONLY').write_text('mixed starting accuracy gate failed\n')


def smoke(folder):
    from diagnose import decompose
    w=World(2026121500,device)
    m=warm(w,folder/'warm',True)
    assert tiny.HEADS==1 and w.bank[w.stream[0],1:].numel()==TOKEN
    check_math()
    dirs={k:setup(m,w,k) for k in BLOCKS}
    decompose(m,w,dirs,folder)
    x=w.bank[:32,:-1]
    y=m(x)
    for k in BLOCKS:
        m.adapter=Increment(w,k,'split')
        assert torch.equal(y,m(x,m.adapter.lookup[:32]))
        with torch.no_grad():
            m.adapter.D.normal_(std=.001)
            z=m(x,m.adapter.lookup[:32])
            assert torch.equal(y[:,:span(k).start],z[:,:span(k).start])
            if k in 'qo':
                assert torch.equal(y[:,12:],z[:,12:])
        m.adapter=None
        for mode in ('shared','split','half','random'):
            branch(m,w,folder,k,mode,.1,2)
    print('smoke PASS',device,flush=True)


def main():
    stage=sys.argv[1]
    print('stage',stage,rank,torch.__version__,torch.cuda.get_device_name() if device=='cuda' else device)
    if stage=='smoke':
        smoke(root/'smoke')
    elif stage.startswith('choose'):
        choose(stage)
    elif stage=='dev':
        w=World(2026121501+rank,device)
        train_dense(w,root/str(w.seed),ADAM)
    elif stage=='calibrate':
        w=World(2026121501+rank,device)
        folder=root/str(w.seed)
        lr=read(root/'mix.json')['lr']
        base=init(w.seed,device)
        base.load_state_dict(torch.load(folder/'warm/warm.pt',map_location=device,weights_only=True)['model'])
        analyze(w,folder,base,model_at(w,folder/('mix'+str(lr))))
    elif stage=='confirm':
        assert read(root/'mix.json')['valid']>=3
        lr=read(root/'mix.json')['lr']
        rates=read(root/'rates.json')
        for offset in (0,4):
            w=World(2026121551+offset+rank,device)
            folder=root/str(w.seed)
            base,m=train_dense(w,folder,[lr])
            analyze(w,folder,base,m,rates)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    main()
