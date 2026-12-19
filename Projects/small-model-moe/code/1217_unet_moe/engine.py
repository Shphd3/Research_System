"""Small-model training. Non-overlapping stages use a single cumulative clock.
All trainable paths see precisely x. y is used only inside CE. No metadata enters forward.
"""
from universal import *
import math,gc,csv,contextlib
import torch
from torch import nn
import torch.nn.functional as F
from telemetry import check_events,save_state,store_rng,load_rng
from events import ObjectiveEvents
from pyramid import Pyramid
from terms import components,check_steps,term_events

def build(kw):
    if 'engine' in kw:
        opts=kw.copy()
        kind=opts.pop('engine')
        if kind=='per_layer':
            if 'resolution' in opts:
                from scale_control import ScaleControl
                return ScaleControl(**opts)
            from per_layer import PerLayer
            return PerLayer(**opts)
        if kind=='inside':
            from inside import Inside
            return Inside(**opts)
        if kind=='roles':
            from roles import Roles
            return Roles(**opts)
        if kind=='split_gate':
            from split_gate import SplitGate
            return SplitGate(**opts)
        if kind=='group_route':
            from group_route import GroupRoute
            return GroupRoute(**opts)
        if kind=='multiscale':
            from multiscale import MultiScale
            return MultiScale(**opts)
        if kind=='condition':
            from condition import Conditional
            return Conditional(**opts)
        if kind=='cross':
            from cross import Cross
            return Cross(**opts)
        if kind=='binding':
            from binding import Bound
            return Bound(**opts)
        if kind=='ranked':
            from ranked import Ranked
            return Ranked(**opts)
        from extensions import extended
        return extended(kind,opts)
    return Pyramid(**kw)

def fingerprint(m, prefix=None):
    params=[v.detach() for k,v in sorted(m.named_parameters()) if prefix is None or k.startswith(prefix)]
    return digest(torch.cat([v.reshape(-1) for v in params]).cpu().numpy())

@torch.no_grad()
def canonical_q_fingerprint(m):
    """Reorder split rows by head before comparing with an unsplit model."""
    vec=dict(m.named_parameters())
    if getattr(m,'relation',None):
        vec.pop(f'layers.{m.depth-1}.relation.weight')
    key='dec_attn.q_proj.' if getattr(m,'query_paths',None) else f'layers.{m.depth-1}.attn.q_proj.'
    if key+'fine' in vec:
        full=(m.dec_attn if getattr(m,'query_paths',None) else m.layers[-1].attn).q_proj.reassemble()
        assert full.numel()==sum(vec.pop(key+x).numel() for x in ('fine','context'))
        assert key+'weight' not in vec
        vec[key+'weight']=full
    return digest(torch.cat([v.detach().reshape(-1) for _,v in sorted(vec.items())]).cpu().numpy())

def snapshot(state):
    # Batch host copies. Never write a tensor while the GPU is still producing it.
    from torch.utils._pytree import tree_map
    cpu=tree_map(lambda x:x.detach().to('cpu',non_blocking=True) if torch.is_tensor(x) and x.is_cuda else x,state)
    torch.cuda.current_stream().synchronize()
    return cpu
def pack_rng(model,opt,c,step,tokens):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),config=c,step=step,tokens=tokens,rng=store_rng('cuda'),data_cursor=step,coordinate='completed_optimizer_updates')
def load_state(c,path,model,opt):
    state=torch.load(path,weights_only=False,map_location='cuda')
    assert state['step']==state['data_cursor'] and state['config']==c
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    load_rng(state['rng'])
    return state['step'],state['tokens']

def make_model(c):
    torch.manual_seed(c['seed'])
    m=build(c['arch']).cuda()
    gp=m.groups()
    pars=[id(p) for block in gp.values() for p in block]
    assert len(pars)==len(set(pars)) and set(pars)=={id(p) for p in m.parameters()}
    assert set(c.get('rates',{}))<=set(gp)
    scales={k:c.get('rates',{}).get(k,1.) for k in gp}
    groups=[]
    for scale in sorted(set(scales.values())):
        for decay in (False,True):
            block=[p for k,g in gp.items() if scales[k]==scale for p in g if (p.ndim>=2)==decay and p.requires_grad]
            if block:groups.append(dict(params=block,scale=scale,lr=torch.tensor(c['lr']*scale,device='cuda'),weight_decay=c['decay'] if decay else 0.))
    opt=torch.optim.AdamW(groups,lr=c['lr'],betas=(.9,.95),eps=1e-8,fused=True,capturable=True)
    if 'decoder_rates' in c:
        from branch import allocate
        allocate(m,opt,c['decoder_rates'])
    return m,opt

def world(c):
    root=ROOT/c['data']
    rec=read(root/'manifest.json')
    assert c['asset_hash']==sha(root/'manifest.json')
    if rec['kind']!='lookup':
        from datasets_plus import other
        return other(c,root,rec)
    assert sha(root/'arrays.npz')==rec['files']['arrays.npz']
    with np.load(root/'arrays.npz',allow_pickle=False) as d:
        k=c['dose'];ep=c.get('epochs',1)
        rng=np.random.default_rng([rec['seed'],348])
        order=np.concatenate([np.arange(rec['warm']),*[rng.permutation(rec['warm']) for _ in range(ep-1)]])
        x,y=[np.concatenate([d[k+'_'+s][order],d['after_'+s]]) for s in ('x','y')]
        flag=np.concatenate([np.zeros(len(order),int),d['rare_count']])
        assert np.bincount(flag)[1]==1024
        post=digest(d['after_x'],d['after_y'])
        tests={}
        for name in ('tail','regular','old','curve'):
            # All early probes have complete counterfactual groups, never shuffled questions.
            a,b=d[name+'_x'],d[name+'_y']
            assert len(b)%16==0 and (b!=b[np.arange(len(b))^1]).all() and (b!=b[np.arange(len(b))^8]).all()
            tests[name]=tuple(torch.as_tensor(g.astype('i8'),device='cuda') for g in (a,b))
    B=c['batch']
    assert x.shape==(len(y),c['arch']['span'])
    assert min(x.min(),y.min())>=0 and max(x.max(),y.max())<rec['vocab']
    assert len(y)%B==0 and len(order)%B==0
    n=len(y)//B
    return dict(x=torch.as_tensor(x.astype('i8'),device='cuda').reshape(n,B,-1),y=torch.as_tensor(y.astype('i8'),device='cuda').reshape(n,B),tests=tests,
                steps=n,counts=np.full(n,B,int),tail_count=np.cumsum(flag.reshape(n,B).sum(1)),stream=digest(x,y),post=post,
                warm=len(order)//B,joint=(len(order)+rec['joint'])//B)

@torch.no_grad()
def evalset(m,bundle,key,c,short=False):
    if c['task']!='lookup':
        from datasets_plus import evaluate
        return evaluate(m,bundle,key,c,short)
    x,y=bundle['tests'][key]
    if short:
        mask=torch.arange(len(x)//16,device=x.device).view(-1,1)
        q=max(1,len(x)//1024)
        ix=(mask[::q]*16+torch.arange(16,device=x.device)).flatten()[:1024]
        x,y=x[ix],y[ix]
    chunks=[]
    with torch.autocast('cuda',torch.bfloat16,enabled=c['bf16']):
        for xx in x.split(512):
            chunks.append(m(xx,last=True)['logits'].float())
    logits=torch.cat(chunks)
    loss=F.cross_entropy(logits,y,reduction='none')
    hits=(logits.argmax(-1)==y)
    a=torch.arange(len(y),device=x.device)
    ok=torch.stack([hits&hits[a^b] for b in [8,1,4]])
    vals=torch.stack((loss.mean(),hits.float().mean(),*ok.float().mean(-1),ok[:2].float().mean(),ok[:2].all(0).float().mean())).cpu().tolist()
    assert np.isfinite(vals).all()
    z=dict(zip(('nll','acc','branch','item','alias','paired','both'),vals))
    z['n']=len(y)
    rec=dict(gold=y.cpu().numpy().astype('u1'),pred=logits.argmax(-1).cpu().numpy().astype('u1'),nll=loss.cpu().numpy())
    return z,rec

def rate(c,u,n):
    if c['task']=='natural' and not c.get('smoke'):
        rows=c['task_config']['rows'] or read(ROOT/c['data']/'manifest.json')['train']
        assert (n-1)*c['batch']<rows<=n*c['batch']
        frac=((u-1)*c['batch']+min(u*c['batch'],rows))/(2*rows)
        return c['lr']*(frac/.05 if frac<=.05 else .1+.45*(1+math.cos(math.pi*(frac-.05)/.95)))
    if c.get('task_config',{}).get('schedule')=='e15' and not c.get('smoke'):
        if u<=32:return u*c['lr']/32
        z=(u-32)/992 if u<=1024 else (u-1025)/(8192-1025)
        return c['lr']*(.1+.45*(1+math.cos(math.pi*z)))
    if c.get('task_config',{}).get('schedule')=='books' and not c.get('smoke'):
        B=c['batch']
        pos=64512*c['task_config'].get('foundation',2)//B
        mid=pos+64512*c['epochs']//B
        # Phase-local rates make common exposure and post-switch comparisons possible.
        if u<=32:return u*c['lr']/32
        if u<=pos:return c['lr']*(.3+.35*(1.+math.cos(math.pi*(u-32)/(pos-32))))
        if u<=mid:return c['lr']*(.4+.3*(1.+math.cos(math.pi*(u-pos-1)/(mid-pos-1))))
        return c['lr']*c['task_config'].get('after_rate',.6)
    warm=min(32,max(1,n-1)) if not c.get('smoke') else 2
    return c['lr']*(u/warm if u<=warm else .35+.325*(1.+math.cos(math.pi*(u-warm)/max(1,n-warm))))
def objective(c,m,x,y):
    with torch.autocast('cuda',torch.bfloat16,enabled=c['bf16']):
        out=m(x,last=y.ndim==1,trace='teacher' in c)
        loss=F.cross_entropy(out['logits'].flatten(0,-2),y.reshape(-1),ignore_index=-100)
        penalty=out['aux']
        total=loss+c['lb']*penalty
        teaching=[]
        if 'teacher' in c:
            from teach import teach_loss
            extra=teach_loss(m,out,y,**c['teacher']['args'])
            total=total+c['teacher']['weight']*extra
            teaching=[extra.detach()]
    return total,loss,penalty,out['loads'],teaching

def iteration(c,m,opt,x,y,lr,guard=None):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:g['lr'].copy_(lr*g['scale'])
    total,loss,aux,loads,teaching=objective(c,m,x,y)
    total.backward()
    grad=nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
    opt.step()
    if guard is not None:guard.apply(m)
    m.update_balance(loads)
    return torch.stack([loss.detach(),aux.detach(),grad.detach(),total.detach(),*loads.detach().flatten().unbind(),*teaching])

class Steps:
    """Capture after three real updates. Capture records kernels only, not a training step."""
    def __init__(self,c,m,opt,d,steps,guard=None):
        self.guard=guard
        self.m,self.opt,self.c,self.d=m,opt,c,d
        self.static=tuple(torch.empty_like(d[k][0]) for k in ('x','y'))+(torch.empty((),device='cuda'),)
        if c['task']=='natural' and not c['smoke']:
            # Materialize full-row count once if this spec requests the entire corpus.
            rows=int(d['counts'].sum())//m.span
            c=dict(c,task_config=dict(c['task_config'],rows=rows))
        self.rates=[rate(c,u+1,steps) for u in range(steps)]
        self.rate=torch.tensor(self.rates,device='cuda')
        self.g=None;self.count=0
    def __call__(self,u):
        self.count+=1
        if self.c['graph'] and self.count==4:
            for t,x in zip(self.static,[self.d['x'][u],self.d['y'][u],self.rate[u]]):t.copy_(x)
            self.g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g,stream=torch.cuda.current_stream()):
                self.watch=iteration(self.c,self.m,self.opt,*self.static,self.guard)
        if self.g is None:return iteration(self.c,self.m,self.opt,self.d['x'][u],self.d['y'][u],self.rate[u],self.guard)
        self.static[0].copy_(self.d['x'][u])
        self.static[1].copy_(self.d['y'][u])
        self.static[2].copy_(self.rate[u])
        self.g.replay()
        return self.watch.clone()

def tensorboard(dst):
    from torch.utils.tensorboard import SummaryWriter
    ev=ObjectiveEvents(dst)
    ev.tb.close()
    ev.tb=SummaryWriter(log_dir=str(dst/'tensorboard'),flush_secs=12)
    return ev

def verify_events(dst,steps,tokens,lb,initial=0):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    general=check_events(dst,steps,tokens)
    e=EventAccumulator(str(dst/'tensorboard'),size_guidance={'scalars':0}).Reload()
    cfg=read(dst/'config.json')
    assert cfg['lb']==lb
    term_events(e,cfg)
    ts=e.Scalars('tokens/train_lm_loss')
    accum=initial
    for tick,n,ce in zip(e.Scalars('progress/tokens_seen'),e.Scalars('progress/effective_tokens_per_update'),ts,strict=True):
        accum+=int(n.value)
        assert int(tick.value)==accum==ce.step
    return general


def run(c,dst,bundle=None,resume=None,verify=False):
    dst.mkdir(parents=True)
    save(dst/'config.json',c)
    d=world(c) if bundle is None else bundle
    t0=time.monotonic()
    m,opt=make_model(c)
    start=0;tokens=0
    base=0
    if 'fork' in c:
        from branch import restore
        start,tokens=restore(c,m,opt)
        base=start
        assert base==d['warm'] and tokens==int(d['counts'][:base].sum())
        save(dst/'branch.json',dict(at_step=base,initial_tokens=tokens,source=c['fork'],multipliers=[g['scale'] for g in opt.param_groups]))
    guard=None
    if 'context_gain' in c:
        from attach_gain import install
        prior=fingerprint(m)
        install(m,c,opt)
    if 'refine' in c:
        from refine import Continual
        prior=fingerprint(m)
        guard=Continual(m,opt,c,d,dst)
    if c.get('guard') is not None:
        from preserve import Preserve
        assert base==d['warm'] and base>0
        guard=Preserve(c,m,d,dst)
    if resume is not None:
        if c.get('post_rates') and not c['smoke'] and resume.name not in ('step%d.pt'%d['warm'],'step%d.pt'%d['base']):
            from branch import allocate
            allocate(m,opt,c['post_rates'])
        start,tokens=load_state(c,resume,m,opt)
        assert tokens==d['counts'][:start].sum()
        save(dst/'resume.json',dict(source=str(resume),sha=sha(resume),step=start,tokens=tokens))
    smoke=c['smoke']
    n=base+8 if smoke else d['steps']
    budget=int(d['counts'][:n].sum())
    standard=c['arch'].get('engine')=='per_layer'
    stem=('tok_emb.','pos_emb') if standard else (('fine_block.','coarse_blocks.','tok_emb.') if m.front=='attention' else ('coarse_blocks.','tok_emb.'))
    backbone=('layers.','lm_head.','tok_emb.','pos_emb') if standard else ('fine_block.','coarse_blocks.','dec_attn.','lm_head.','tok_emb.','pos_emb')
    channels=([f'layer{j}_load{i}' for j in range(m.depth) for i in range(m.experts)]
              if standard else [f'load{i}' for i in range(m.experts)])
    info=dict(cursor=start,start_targets=tokens,initial=fingerprint(m),backbone=fingerprint(m,backbone),
              stem=fingerprint(m,stem),seed=c['seed'],params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
              counts={k:sum(p.numel() for p in g) for k,g in m.groups().items()},steps=n,budget=budget,stream=d['stream'],post=d['post'],
              started=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),device=torch.cuda.current_device(),torch=str(torch.__version__),
              cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    if 'refine' in c or 'context_gain' in c:info['prior']=prior
    if (standard and (c['arch'].get('coupling') or c['arch'].get('relation'))) or c['arch'].get('query_paths'):
        if c['arch'].get('relation') and start==0:
            assert not torch.count_nonzero(m.layers[-1].relation.weight).item()
            info['zero_initial_relation']=True
        info['canonical_initial']=canonical_q_fingerprint(m)
    save(dst/'start.json',info)
    m.train()
    torch.cuda.reset_peak_memory_stats()
    stepper=Steps(c,m,opt,d,n,guard)
    ev=tensorboard(dst)
    initial=tokens
    if smoke:
        marks={base+4,base+8};tests={base+8:('curve',)}
    elif c['task']=='lookup':
        a,b=d['warm'],d['joint']
        assert (b-a)%8==0
        marks={a,b,n}
        tests={j:('tail',) for j in range(a,b+1,(b-a)//8)}
        for j in {a,b,n}:tests[j]=('tail','old','regular')
        for j in [a//4,a//2,3*a//4]:tests[j]=('curve','old')
    else:
        from datasets_plus import points
        marks,tests=points(c,d)
    stats=[];history=[];evals=[];checkpoints={};trainsec=0.;timing=[]
    if base and not smoke:
        leaf=ROOT/c['fork']['path']
        evals=read(leaf/'curve.json')
        assert evals[-1]['step']==base
        for f in leaf.glob('*_*.npz'):shutil.copyfile(f,dst/f.name)
    torch.cuda.synchronize();clock=time.monotonic()
    running_tokens=0
    for u in range(start,n):
        i=u+1
        if c.get('post_rates') and not smoke and u==d['warm']:
            from branch import allocate
            assert not stats and (u==start or u in marks)
            allocate(m,opt,c['post_rates'])
            save(dst/'switch.json',dict(at_step=u,multipliers=[g['scale'] for g in opt.param_groups],initial=fingerprint(m)))
            stepper=Steps(c,m,opt,d,n)
        k=int(d['counts'][u])
        if c['task']=='natural' and k<c['batch']*m.span:
            # The load regularizer and the bias update must never see padded rows.
            b=k//m.span
            assert b*m.span==k and i==n and b>0
            stats.append(iteration(c,m,opt,d['x'][u,:b],d['y'][u,:b],stepper.rate[u]))
        else:stats.append(stepper(u))
        tokens+=k;running_tokens+=k
        if i==start+1 or i%32==0 or i in marks or i in tests or smoke:
            records=torch.stack(stats).cpu().numpy().astype('f8')
            dt=time.monotonic()-clock;trainsec+=dt
            assert np.isfinite(records).all(),(i,records)
            check_steps(c,records)
            # Cumulative counters must agree with the independent target count.
            base=i-len(records)
            increments=d['counts'][base:i]
            assert int(increments.sum())==running_tokens and int(d['counts'][:i].sum())==tokens
            if i==start+1:assert int(d['y'][u].ne(-100).sum())==k
            losses,aux,gn,total,*loads=np.average(records,axis=0,weights=increments)
            guide={'balance':(float(aux),c['lb'])}
            if 'teacher' in c:guide['teach']=(float(loads.pop()),c['teacher']['weight'])
            assert len(loads)==len(channels)
            lr=stepper.rates[i-1]
            ev.log(i,tokens,running_tokens,float(losses),lr,extra={'grad_norm':gn,**{f'optimizer_group_{i}_lr':lr*g['scale'] for i,g in enumerate(opt.param_groups)},**dict(zip(channels,loads,strict=True))},
                   guide=guide)
            history.extend(records.tolist())
            timing.append(dict(step=i,tokens=tokens,increment=running_tokens,lr=lr,ce=losses,grad_norm=gn,aux=aux,objective=total,loads=loads,components=guide,train_step_seconds=dt/len(records)))
            if i==start+1 or i in tests or i in marks or i%256==0:
                ev.tb.flush()
                print(dst.name,i,tokens,round(float(losses),5),round(trainsec,2),flush=True)
                save(dst/'current.json',timing[-1])
            stats.clear();running_tokens=0
            if i in marks and (not c.get('compact') or smoke or i==n):
                # Verify step counter in live optimizer, including graph replays.
                own=next(iter(opt.state.values()))
                assert int(own['step'].item())==i
                path=dst/('final.pt' if i==n else 'step%d.pt'%i)
                live=snapshot(pack_rng(m,opt,c,i,tokens))
                save_state(path,live)
                checkpoints[path.name]=dict(sha=sha(path),step=i,tokens=tokens)
                if smoke or i==n:
                    r=torch.load(path,map_location='cpu',weights_only=False)
                    assert r['config']==c and r['tokens']==tokens and r['step']==i
                    assert all(torch.equal(v,r['model'][k]) for k,v in live['model'].items())
                    assert all(torch.isfinite(v).all() for v in r['model'].values())
                    del r
                del live
                save(dst/'checkpoints.json',checkpoints)
            if i in tests:
                m.eval()
                evrow=dict(step=i,tokens=tokens,tail_seen=int(d['tail_count'][u]))
                for key in tests[i]:
                    brief,raw=evalset(m,d,key,c,short=(i not in marks and key!='tail'))
                    if raw:np.savez(dst/(key+'_'+str(i)+'.npz'),**raw)
                    evrow[key]=brief
                    for metric in ('nll','paired','acc'):
                        if metric in brief:ev.tb.add_scalar('validation/'+key+'/'+metric,brief[metric],tokens)
                evals.append(evrow)
                save(dst/'curve.json',evals)
                if 'tail' in evrow and i in marks:
                    print('PROBE',i,*(f'{k}={evrow[k].get("paired",evrow[k].get("nll")):.5f}' for k in tests[i]),flush=True)
                m.train()
            torch.cuda.synchronize();clock=time.monotonic()
    ev.close()
    if guard is not None:guard.verify(m,dst)
    assert tokens==budget and len(history)==n-start
    np.savez(dst/'updates.npz',rows=np.asarray(history),columns=['ce','balance','grad_norm','loss']+channels+(['teach'] if 'teacher' in c else []),
             count=d['counts'][start:n],lr=stepper.rates[start:],tail_count=d['tail_count'][start:n])
    save(dst/'blocks.json',timing)
    if verify or smoke:save(dst/'events.json',verify_events(dst,n,tokens,c['lb'],initial))
    report=dict(info=info,evals=evals,seconds=trainsec,elapsed=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated(),
                first_loss=history[0][0],last_loss=history[-1][0],final=fingerprint(m),sha=checkpoints['final.pt']['sha'])
    save(dst/'metrics.json',report)
    if 'fork' in c:
        from branch import control
        control(c,dst)
    print('DONE',dst.name,n,round(trainsec,2),round(report['elapsed'],2),report['sha'][:10],flush=True)
    del stepper,m,opt
    return report

def compare_restarts(a,b):
    # Integer clocks, identical objective sequence, weights, running buffers and Adam states.
    prev=torch.load(a/'final.pt',map_location='cpu',weights_only=False)
    now=torch.load(b/'final.pt',map_location='cpu',weights_only=False)
    for k in ('tokens','step','data_cursor','config'):assert prev[k]==now[k]
    def check(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:check(x[k],y[k])
        elif isinstance(x,(tuple,list)):
            for u,v in zip(x,y,strict=True):check(u,v)
        elif torch.is_tensor(x):torch.testing.assert_close(x,y,rtol=0.,atol=0.)
        else:assert x==y
    check(prev['model'],now['model'])
    check(prev['optimizer'],now['optimizer'])
    with np.load(a/'updates.npz') as p,np.load(b/'updates.npz') as q:
        assert np.array_equal(p['rows'][4:],q['rows'])
    return dict(exact=True,hash_a=read(a/'metrics.json')['final'],hash_b=read(b/'metrics.json')['final'],tokens=now['tokens'],steps=now['step'])
