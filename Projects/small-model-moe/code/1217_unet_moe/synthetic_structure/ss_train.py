"""A short accounting-complete, paired branch trainer on a single local GPU."""
import argparse
import gc
import hashlib
import itertools
import json
import shutil
import time

from ss_inputs import *
import ss_group
from ss_model import build, coefficient, MODES
from engine import ObjectiveEvents, check_events, store_rng, load_rng, save_state, fingerprint

LABS = ('ce','balance','grad_norm','total')
TRAIN = dict(optimizer='fused AdamW', lr=.003, warmup=8, betas=[.9,.95], eps=1.e-8,
             weight_decay=.01, clip=1., batch=BATCH, accumulation=1, dtype='fp32',
             token='one scored answer per example', loss='mean natural-log CE over 128 valid answers',
             balance='group width * dot(mean expert selection,mean routing probability), mean over groups')


def step(model,opt,x,name,y,rate,coef):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g['lr'].copy_(rate)
    out = model(x,name)
    ce = F.cross_entropy(out['logits'],y)
    aux = out['aux']
    total = ce + coef*aux
    extras = []
    if model.mode in ss_group.ARMS:
        grouped = ss_group.raw_loss(model.mode,out,name,y)
        total = total + ss_group.weight(model.mode)*(grouped-ce)
        extras = [grouped.detach().reshape(1)]
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),TRAIN['clip'],foreach=True)
    opt.step()
    return torch.cat([torch.stack([ce,aux,norm,total]).detach(),out['loads'].detach().flatten(),*extras])


class Graph:
    """Warm up with 3 actual updates. Capture does not advance the optimizer."""
    def __init__(self,m,opt,d,coef,lr):
        rates = [lr*min((k+1)/TRAIN['warmup'],1.) for k in range(END)]
        self.data = [*d,torch.tensor(rates,device='cuda')]
        self.static = [torch.empty_like(x[0]) for x in self.data]
        self.m,self.opt,self.coef = m,opt,coef
        self.rates = np.array(rates)
        self.count = 0
        self.g = None

    def __call__(self,i):
        self.count += 1
        if self.count < 4:
            return step(self.m,self.opt,*(v[i] for v in self.data),self.coef)
        for t,d in zip(self.static,self.data):
            t.copy_(d[i])
        if self.g is None:
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g,stream=torch.cuda.current_stream()):
                self.out = step(self.m,self.opt,*self.static,self.coef)
        self.g.replay()
        return self.out.clone()


def check_log(dest,n,coef,rows,mu):
    import numpy as np
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    tags = check_events(dest,n,n*BATCH)
    e = EventAccumulator(str(dest/'tensorboard')).Reload()
    for axis,key,k in [('tokens','train_lm_loss',0),('updates','train_lm_loss',0),
                       ('tokens','train_total_loss',3),('updates','train_total_loss',3)]:
        tag = axis+'/'+key
        v = e.Scalars(tag)
        step = np.asarray([a.step for a in v])//(BATCH if axis=='tokens' else 1)
        np.testing.assert_allclose([a.value for a in v],rows[step-1,k],atol=2e-6)
    for axis,scale in [('tokens',BATCH),('updates',1)]:
        for suffix in ['raw','weighted','coefficient']:
            tag = axis+'/loss_component/balance_'+suffix
            vals = e.Scalars(tag)
            ix = np.array([a.step for a in vals])
            assert ix[-1]==n*scale and (np.diff(ix)>0).all()
            q = rows[ix//scale-1,1]
            expected = {'raw':q,'weighted':coef*q,'coefficient':0*q+coef}[suffix]
            np.testing.assert_allclose([a.value for a in vals],expected,atol=1e-6)
            tags['tags'].append(tag)
    if mu:
        for axis,scale in [('tokens',BATCH),('updates',1)]:
            for suffix in ['raw','weighted','coefficient']:
                tag = axis+'/loss_component/group_gap_'+suffix
                vals = e.Scalars(tag)
                ix = np.array([a.step for a in vals])
                assert ix[-1]==n*scale and (np.diff(ix)>0).all()
                q = rows[ix//scale-1,-1]-rows[ix//scale-1,0]
                expected = {'raw':q,'weighted':mu*q,'coefficient':0*q+mu}[suffix]
                np.testing.assert_allclose([a.value for a in vals],expected,atol=1e-6)
                tags['tags'].append(tag)
    save(dest/'events.json',tags)


def initialize(spec,restore=None):
    torch.manual_seed(spec['seed'])
    m = build(spec['mode']).cuda().train()
    trial = spec['train']
    opt = torch.optim.AdamW(m.parameters(),lr=torch.tensor(trial['lr'],device='cuda'),
                            betas=tuple(trial['betas']),eps=trial['eps'],weight_decay=trial['weight_decay'],
                            fused=True,capturable=True)
    if restore:
        ck = torch.load(restore,map_location='cpu',weights_only=False)
        assert ck['config']==spec and ck['data_cursor']==ck['step']
        m.load_state_dict(ck['model'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        for g in opt.param_groups:
            g['lr'] = g['lr'].to('cuda')
        load_rng(ck['rng'])
        return m,opt,ck
    return m,opt,None


def same(a,b):
    if torch.is_tensor(a): assert torch.equal(a,b)
    elif isinstance(a,np.ndarray): assert np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): same(x,y)
    else: assert a==b


def config(item,cell,mode,bundle):
    w = item['w']
    tr = {**TRAIN,'lr':bundle['lr']}
    if mode in {'serial_kl','pause_kl'}:
        tr['balance'] = '0.5*(KL(uniform || first soft usage) + 4*dot(second hard usage, second soft usage))'
    elif mode=='serial_l2':
        tr['balance'] = '0.5*(4*sum(first soft usage squared) + 4*dot(second hard usage, second soft usage))'
    if mode=='serial_temp': tr['router_inv_temperature'] = [2.,4.]
    if mode in ss_group.ARMS:
        tr['group_gap'] = dict(weight=ss_group.weight(mode),raw='grouped NLL minus ordinary per-instance NLL',
                               reduction='per supervised answer',mode=mode)
    return dict(w=w,cell=cell,mode=mode,seed=100000+w,train=tr,parent=bundle['digest'],
                reader=item['lector'],data=bundle['data'],stream=item['train'],schedule=sha(HERE/'ss_tasks.py'),
                target=item['targets'][cell],balance=coefficient(mode),fingerprint=bundle['source'])


def train(dest,spec,content,stop=END,restore=None):
    dest.mkdir(parents=True)
    t0 = time.monotonic()
    save(dest/'config.json',spec)
    m,opt,ck = initialize(spec,restore)
    d,truth = content.targets(spec['cell'])
    coef = spec['balance']
    mu = ss_group.weight(spec['mode'])
    graph = Graph(m,opt,d,coef,spec['train']['lr'])
    budget = m.budget()
    assert budget['total']==sum(v.numel() for v in m.parameters())
    assert budget['trainable']==sum(v.numel() for v in m.parameters() if v.requires_grad)
    oldstep = 0 if ck is None else ck['step']
    history = [] if ck is None else ck['history'].tolist()
    starting = fingerprint(m) if ck is None else ck['start']
    outputs = {} if ck is None else ck['outputs']
    measures = {}
    def observe(phase):
        if not hasattr(m,'snapshot'): return
        for name,array in m.snapshot().items():
            measures[phase+'_'+name] = array
    observe('initial')
    strategy = dict(start=starting,budget=budget,restore=str(restore) if restore else None,
                    gpu=torch.cuda.get_device_name(),parent=spec['parent'],seed=spec['seed'])
    save(dest/'start.json',strategy)
    assert len(history)==oldstep<stop
    events = ObjectiveEvents(dest)

    def emit(k,row):
        if k==1 or k%16==0 or k in GRID or k==stop:
            loss,balance,norm,total = map(float,row[:4])
            assert np.isfinite(row).all()
            guide = {'balance':(balance,coef)}
            if mu:
                guide['group_gap'] = (float(row[-1])-loss,mu)
                for axis,tick in [('tokens',k*BATCH),('updates',k)]:
                    events.tb.add_scalar(axis+'/grouped_nll',float(row[-1]),tick)
            events.log(k,k*BATCH,BATCH,loss,graph.rates[k-1],extra=dict(train_total_loss=total,
                       grad_norm=norm),guide=guide)
    for k,v in enumerate(history,1): emit(k,v)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    blocks = []
    end = oldstep
    rolls = []
    t = time.monotonic()
    for i in range(oldstep,stop):
        k = i+1
        rolls.append(graph(i))
        if k in GRID or k==stop or k%64==0:
            rows = torch.stack(rolls).cpu().numpy()
            elapsed = time.monotonic()-t
            assert np.isfinite(rows).all()
            extra = mu*(rows[:,-1]-rows[:,0])
            np.testing.assert_allclose(rows[:,0]+coef*rows[:,1]+extra,rows[:,3],atol=2e-6)
            np.testing.assert_allclose(rows[:,4:-1 if mu else None].sum(1),1.,atol=2e-5)
            blocks.append(dict(from_step=end,to_step=k,elapsed=elapsed,first_ce=float(rows[0,0]),
                               last_ce=float(rows[-1,0])))
            history.extend(rows.tolist())
            for offset,v in enumerate(rows,1): emit(end+offset,v)
            end = k
            rolls = []
            if k in GRID:
                outputs[GRID[k]] = evaluate(m,content,truth)
                observe(GRID[k])
            save(dest/'current.json',dict(step=k,tokens=k*BATCH,last=blocks[-1]))
            torch.cuda.synchronize()
            t = time.monotonic()
    events.close()
    history = np.asarray(history,dtype='f4')
    assert len(history)==stop
    assert all(int(v['step'].item())==stop for v in opt.state.values())
    cols = list(LABS)+[f'load{j}' for j in range(history.shape[1]-4-int(bool(mu)))] + (['grouped_nll'] if mu else [])
    np.savez(dest/'updates.npz',rows=history,columns=cols,counts=np.repeat(BATCH,stop),
             lr=graph.rates[:stop],rare=np.array([((u>=WARM) and (u<JOINT))*24 for u in range(stop)]))
    check_log(dest,stop,coef,history,mu)
    save(dest/'blocks.json',blocks)
    state = dict(config=spec,model=m.state_dict(),optimizer=opt.state_dict(),rng=store_rng('cuda'),
                 step=stop,tokens=stop*BATCH,data_cursor=stop,history=history,start=starting,outputs=outputs)
    save_state(dest/'final.pt',state)
    if measures: np.savez(dest/'geometry.npz',**measures)
    metrics = dict(start=starting,final=fingerprint(m),budget=budget,step=stop,tokens=stop*BATCH,
                   eval=summarize(content.mask,outputs,truth),updates=sum(q['elapsed'] for q in blocks),
                   peak=torch.cuda.max_memory_allocated(),sha=sha(dest/'final.pt'),wall=time.monotonic()-t0)
    save(dest/'metrics.json',metrics)
    print('done',dest.name,stop,round(metrics['updates'],3),round(metrics['wall'],3),
          round(float(history[-1,0]),4),metrics['sha'][:12],flush=True)
    return metrics



def freeze(root,tag,arms,cells,lr):
    path = root/'src'
    path.mkdir(parents=True)
    src = ['sources.py','ss_inputs.py','ss_tasks.py','ss_train.py','ss_model.py','gates.py']
    for f in ['ss_extra.py','ss_compose.py','ss_serial.py','ss_likelihood.py','ss_group.py']:
        if (HERE/f).exists(): src.append(f)
    for f in src: shutil.copyfile(HERE/f,path/f)
    extra = [BASE/'engine.py', BASE/'universal.py', BASE/'../1216_causal_experts/events.py',
             BASE/'../1215_attention_update_allocation/telemetry.py']
    extras = {str(z.resolve()):sha(z) for z in extra}
    strict(['um1217_inputs_ss_reader','um1217_inputs_'+tag],root/'access.json')
    readm = verify('inputs/ss_reader')
    data = verify('inputs/'+tag)
    assert data['reader']==sha(ROOT/'inputs/ss_reader/manifest.json')
    assert data['steps']==END and data['batch']==BATCH and data['snapshots']==list(GRID)
    assert sha(path/'ss_tasks.py')==data['files']['ss_tasks.py']
    if data['kind']!='isolated':
        assert sha(path/'ss_compose.py')==data['files']['ss_compose.py']
        certificate = ROOT/'certificates'/tag
        source = read(certificate/'manifest.json')
        assert source['data_hash']==sha(ROOT/'inputs'/tag/'manifest.json')
        check_files(certificate,source['files'])
        assert source['all_identified']
        extras[str(certificate/'manifest.json')] = sha(certificate/'manifest.json')
    shutil.copyfile(LOG,root/'prior.md')
    cfg = dict(data=tag,digest=sha(ROOT/f'inputs/{tag}/manifest.json'),reader=data['reader'],
               source={f:sha(path/f) for f in src},extras=extras,torch=str(torch.__version__),
               gpu=torch.cuda.get_device_name(),mem=int(torch.cuda.get_device_properties(0).total_memory),
               readers=[a['parameters'] for a in readm['records']],lr=lr,modes=list(arms),
               cells=list(cells),prior=sha(root/'prior.md'),launch=sys.argv)
    save(root/'config.json',cfg)
    return data,cfg


def qualification(root,data,config_base,arms):
    item = data['records'][0]
    c = Contents(config_base['data'],item)
    reports = {}
    for mode in arms:
        spec = config(item,'c1n1',mode,config_base)
        d = root/'check'/mode
        ref,first,second = d/'full',d/'first',d/'second'
        meta = train(ref,spec,c,16)
        train(first,spec,c,8)
        after = train(second,spec,c,16,first/'final.pt')
        assert after['final']==meta['final']
        u,v = [torch.load(x/'final.pt',map_location='cpu',weights_only=False) for x in (ref,second)]
        for key in u: same(u[key],v[key])
        reports[mode] = dict(budget=meta['budget'],restored=after['final'],first=meta['start'])
    std = [v for k,v in reports.items() if k in MODES]
    assert len({v['first'] for v in std})<=1
    assert len({tuple(v['budget'].values()) for v in std})<=1
    save(root/'qualified.json',reports)
    print('resume verified',len(reports),flush=True)


def suite(name,tag,arms,cells,lr,check_only=False):
    assert name.startswith('ss_')
    base = ROOT/name
    base.mkdir()
    assert len(set(arms))==len(arms) and all(c in CELLS for c in cells)
    data,spec = freeze(base,tag,arms,cells,lr)
    qualification(base,data,spec,arms)
    if check_only: return
    records = []
    for item in data['records']:
        w = item['w']
        content = Contents(tag,item)
        order = list(itertools.product(cells,arms))
        rng(w,506).shuffle(order)
        common_seed = set()
        for cell,mode in order:
            cfg = config(item,cell,mode,spec)
            arm = f'w{w}_{cell}_{mode}'
            m = train(base/'train'/arm,cfg,content)
            assert m['step']==END and m['tokens']==END*BATCH
            if mode in MODES: common_seed.add(m['start'])
            records.append(dict(w=w,mode=mode,cell=cell,name=arm,sha=m['sha']))
        assert len(common_seed)<=1
        for mode in arms:
            dirs = [base/'train'/r['name'] for r in records if r['mode']==mode and r['w']==w]
            starts = [np.load(d/'updates.npz')['rows'][:WARM] for d in dirs]
            for current in starts:
                np.testing.assert_array_equal(starts[0],current)
        print('verified common warmup',w,len(order),flush=True)
    assert len(records)==len(cells)*len(arms)*len(data['records'])
    for f,h in spec['source'].items():
        assert sha(base/'src'/f)==h
    seal(base,dict(id='um1217_'+name,checks=spec['source'],records=records,kind=data['kind']))
    register(name)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('tag')
    a.add_argument('--arms',nargs='+',default=MODES)
    a.add_argument('--cells',nargs='+',default=CELLS)
    a.add_argument('--lr',type=float,default=TRAIN['lr'])
    a.add_argument('--check-only',action='store_true')
    o = a.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    with torch.cuda.stream(torch.cuda.Stream()):
        suite(o.name,o.tag,o.arms,o.cells,o.lr,o.check_only)

