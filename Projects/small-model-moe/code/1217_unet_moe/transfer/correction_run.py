"""Reuses the original SS2 loader, scheduler and continuation tests with two supervised branches."""
import run as ctx
from run import st,torch,os,shutil,argparse,sha,SITE,save
from ss_train import (BATCH,END,JOINT,WARM,GRID,TRAIN,Graph,initialize,store_rng,save_state,
                      summarize,fingerprint,time,np,check_events,ObjectiveEvents,read)
from torch.nn import functional as F
from product_features import normalized_step_
from factor import Factor,parse

_base_spec=st.config
def config(item,cell,k,bundle):
    c=_base_spec(item,cell,k,bundle)
    c['train'].update(secondary='sum coarse CE and corrected CE. Detached coarse and normalized readout in correction',
                      conditional_sgd=dict(gain=parse(k)[2],shrink=.005,keep=192,full=512,
                         rule='W=(1-.005*warm)W - gain*128*warm*grad with per-example mean NLL',
                         momentum=0.,warmup=8,smoothing=.05,clipped=False))
    return c

def coefficient(mode):
    return 0. if parse(mode)[0]=='unb' else .01

def freeze(root,tag,arms,cells,lr):
    d,c=ctx.freeze(root,tag,arms,cells,lr)
    for f in ['product_features.py','factor.py','correction_run.py']:
        shutil.copyfile(SITE/f,root/'src'/f)
        c['source'][f]=sha(root/'src'/f)
    save(root/'config.json',c)
    return d,c

LABS=('ce','balance','grad_norm','total','coarse','private_norm')
def step(model,opt,x,name,y,rate,coef):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:g['lr'].copy_(rate)
    out=model(x,name)
    ce=F.cross_entropy(out['logits'],y)
    coarse=F.cross_entropy(out['coarse'],y)
    bal=out['aux']
    total=ce+coarse+coef*bal
    total.backward()
    priv=model.private.grad.norm()
    normalized_step_(model.private,rate/.003,model.gain,BATCH,model.shrink)
    model.private.grad=None
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),TRAIN['clip'],foreach=True)
    opt.step()
    return torch.cat([torch.stack([ce,bal,norm,total,coarse,priv]).detach(),out['loads'].detach().flatten()])

@torch.no_grad()
def evaluate(model,content,truth):
    # Save a no-correction counterfactual from the very same forward pass.
    previous=[]
    def store(module,args,out):
        previous.append((out['coarse'],out.get('hard_coarse',out['coarse'])))
    h=model.register_forward_hook(store)
    try:a=st.evaluate(model,content,truth)
    finally:h.remove()
    y=torch.as_tensor(truth,device='cuda',dtype=torch.long)
    for i,label in enumerate(('coarse','coarse_hard')):
        logits=torch.cat([p[i] for p in previous])
        loss=F.cross_entropy(logits,y,reduction='none')
        assert torch.isfinite(loss).all()
        a[label+'_pred']=logits.argmax(-1).cpu().numpy().astype('u1')
        a[label+'_nll']=loss.cpu().numpy()
    return a

def check_log(dest,n,coef,rows):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    st.check_log(dest,n,coef,rows)
    e=EventAccumulator(str(dest/'tensorboard')).Reload()
    meta=read(dest/'events.json')
    for axis,scale in [('tokens',BATCH),('updates',1)]:
        for name in ['raw','weighted','coefficient']:
            k=axis+'/loss_component/coarse_'+name
            nums=e.Scalars(k)
            ix=np.array([x.step for x in nums])
            assert ix[-1]==n*scale and (np.diff(ix)>0).all()
            v=rows[ix//scale-1,4]
            np.testing.assert_allclose([x.value for x in nums],np.ones_like(v) if name=='coefficient' else v,atol=2e-6)
            meta['tags'].append(k)
    save(dest/'events.json',meta)

# Adapted from the frozen ss_p3 training loop. The new metrics have two extra columns.

def train(dest,spec,content,stop=END,restore=None):
    dest.mkdir(parents=True)
    t0 = time.monotonic()
    save(dest/'config.json',spec)
    m,opt,ck = initialize(spec,restore)
    d,truth = content.targets(spec['cell'])
    coef = spec['balance']
    graph = Graph(m,opt,d,coef,spec['train']['lr'])
    budget = m.budget()
    assert budget['total']==sum(v.numel() for v in m.parameters())
    assert budget['trainable']==sum(v.numel() for v in m.parameters() if v.requires_grad)
    oldstep = 0 if ck is None else ck['step']
    history = [] if ck is None else ck['history'].tolist()
    starting = fingerprint(m) if ck is None else ck['start']
    outputs = {} if ck is None else ck['outputs']
    strategy = dict(start=starting,budget=budget,restore=str(restore) if restore else None,
                    gpu=torch.cuda.get_device_name(),parent=spec['parent'],seed=spec['seed'])
    save(dest/'start.json',strategy)
    assert len(history)==oldstep<stop
    events = ObjectiveEvents(dest)

    def emit(k,row):
        if k==1 or k%16==0 or k in GRID or k==stop:
            loss,balance,norm,total = map(float,row[:4])
            assert np.isfinite(row).all()
            events.log(k,k*BATCH,BATCH,loss,graph.rates[k-1],extra=dict(train_total_loss=total,
                       grad_norm=norm,private_grad_norm=float(row[5]),private_step=m.gain*BATCH*graph.rates[k-1]/.003),guide={'balance':(balance,coef),'coarse':(float(row[4]),1.)})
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
            np.testing.assert_allclose(rows[:,0]+coef*rows[:,1]+rows[:,4],rows[:,3],atol=2e-6)
            np.testing.assert_allclose(rows[:,6:].sum(1),1.,atol=2e-5)
            blocks.append(dict(from_step=end,to_step=k,elapsed=elapsed,first_ce=float(rows[0,0]),
                               last_ce=float(rows[-1,0])))
            history.extend(rows.tolist())
            for offset,v in enumerate(rows,1): emit(end+offset,v)
            end = k
            rolls = []
            if k in GRID:
                outputs[GRID[k]] = evaluate(m,content,truth)
            save(dest/'current.json',dict(step=k,tokens=k*BATCH,last=blocks[-1]))
            torch.cuda.synchronize()
            t = time.monotonic()
    events.close()
    history = np.asarray(history,dtype='f4')
    assert len(history)==stop
    assert all(int(v['step'].item())==stop for v in opt.state.values())
    cols = list(LABS)+[f'load{j}' for j in range(history.shape[1]-6)]
    np.savez(dest/'updates.npz',rows=history,columns=cols,counts=np.repeat(BATCH,stop),
             lr=graph.rates[:stop],private_step=m.gain*BATCH*graph.rates[:stop]/.003,rare=np.array([((u>=WARM) and (u<JOINT))*24 for u in range(stop)]))
    check_log(dest,stop,coef,history)
    save(dest/'blocks.json',blocks)
    state = dict(config=spec,model=m.state_dict(),optimizer=opt.state_dict(),rng=store_rng('cuda'),
                 step=stop,tokens=stop*BATCH,data_cursor=stop,history=history,start=starting,outputs=outputs)
    save_state(dest/'final.pt',state)
    metrics = dict(start=starting,final=fingerprint(m),budget=budget,step=stop,tokens=stop*BATCH,
                   eval=summarize(content.mask,outputs,truth),updates=sum(q['elapsed'] for q in blocks),
                   peak=torch.cuda.max_memory_allocated(),sha=sha(dest/'final.pt'),wall=time.monotonic()-t0)
    save(dest/'metrics.json',metrics)
    print('done',dest.name,stop,round(metrics['updates'],3),round(metrics['wall'],3),
          round(float(history[-1,0]),4),metrics['sha'][:12],flush=True)
    return metrics

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('data')
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--cells',nargs='+',default=st.CELLS)
    args=p.parse_args()
    st.freeze=freeze;st.config=config;st.coefficient=coefficient
    st.step=step;st.train=train;st.build=Factor
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    with torch.cuda.stream(torch.cuda.Stream()):
        st.suite(args.name,args.data,args.arms,args.cells,.003)

