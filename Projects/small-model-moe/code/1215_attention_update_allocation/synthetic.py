"""Full CE synthetic continuation. Timing and parameter updates are measured, never inferred from accuracy."""
import copy,time,os,json,math,hashlib
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from split import basis,library,dirder,sub,proposal,parts,dense_gates,dot,add,linear,length,DEFS,partition,check_math
from telemetry import Events,save_state,write_json,store_rng,load_rng,check_events
from tiny import LM,Expert,gain,objective,WIDTH
from world import BATCH,TARGETS,ANSWER,WARM,MIX,REPLAY,EVAL_EVERY,World
ADAM=(.0003,.001,.003)
SGD=(.03,.1,.3)
PRE=.003
ORDINARY_LR=.001
TOKEN=BATCH*TARGETS
ACTIONS=('a0','a1','mid','equal','shrink','learn','half','cmatch')
def init(seed,device):
    torch.manual_seed(seed)
    return LM().to(device)
def sync(w):
    if w.device=='cuda':torch.cuda.synchronize()
def adam(params,lr,device):
    return torch.optim.AdamW(params,lr=lr,weight_decay=0.,betas=(.9,.95),fused=(device=='cuda'))
def frozen_lut(model,w,gate,which):
    with torch.no_grad():
        trace={}
        model(w.bank[:,:-1],trace=trace)
        p=dense_gates(F.linear(gain(trace[which]),gate))
        # Across all counterfactual answers a fixed prefix has identical gates; no lookup uses its future.
        sample=w.bank[:64,:-1].clone()
        sample[:,ANSWER+1:]=sample[:,ANSWER+1:].roll(4,0)
        d={}
        model(sample,trace=d)
        alter=dense_gates(F.linear(gain(d[which]),gate))
        assert (p[:64,:ANSWER+1]-alter[:,:ANSWER+1]).abs().max()<1e-5
    return p

@torch.no_grad()
def evaluate(m,w,fixed=None,by_cell=False):
    ids=w.bank
    logits=m(ids[:,:-1],fixed)
    ll=objective(logits,ids,'none').reshape(192,4,TARGETS)
    pred=logits.argmax(-1).reshape(192,4,TARGETS)
    acc=pred.eq(ids[:,1:].reshape_as(pred)).float()
    rare,reg=w.rare_t,w.reg_t
    ans=ll[:,:,ANSWER]
    hit=acc[:,:,ANSWER]
    weights=w.prob_t
    def balanced(x):return (1-w.count/(MIX*BATCH))*x[reg,:3].mean()+w.count/(MIX*BATCH)*(x[rare,:3].mean(1)*weights).sum()
    row=dict(tail=ans[rare,:3].mean(),old=ans[reg,:3].mean(),
             macro_acc=hit[rare,:3].mean(),old_acc=hit[reg,:3].mean(),
             unseen=ans[rare,3].mean(),unseen_acc=hit[rare,3].mean(),
             unseen_old=ans[reg,3].mean(),unseen_old_acc=hit[reg,3].mean(),
             general=balanced(ll.mean(-1)),weighted_tail=(weights*ans[rare,:3].mean(1)).sum(),
             first10=ans[rare[:10],:3].mean(),last10=ans[rare[-10:],:3].mean())
    if m.adapter is not None and not m.adapter.deploy:
        p=m.adapter.gates.reshape(192,4,TARGETS,4)
        pr=p[rare,:3,ANSWER].reshape(-1,4)
        normal=p[reg,:3,ANSWER].reshape(-1,4)
        row.update(gate_self=pr.square().sum(1).mean(),gate_cross=pr.mean(0)@normal.mean(0),
                   min_load=p.mean((0,1,2)).amin(),max_load=p.mean((0,1,2)).amax())
        # Compare an exception with regular towns sharing its exact job. Mean across paraphrases.
        same=(rare[:,None]%16==reg[None,:]%16).float()
        match=same@p[reg,:3,ANSWER].mean(1)/same.sum(1,keepdim=True)
        row['gate_samejob']=(p[rare,:3,ANSWER].mean(1)*match).sum(1).mean()
    names=list(row)
    numbers=torch.stack(list(row.values())).cpu().tolist()
    out=dict(zip(names,numbers))
    assert np.isfinite(numbers).all()
    if by_cell:
        out.update(cell_nll=ans[rare,:3].mean(1).tolist(),cell_acc=hit[rare,:3].mean(1).tolist(),
                   cell_new=ans[rare,3].tolist(),cell_old=ans[reg,:3].mean(1).tolist())
        if m.adapter is not None:
            out['load']=p.mean((0,1,2)).tolist()
            out['answer_gate']=p[:,:,ANSWER].mean(1).tolist()
    return out

def warm(w,path,smoke=False):
    m=init(w.seed,w.device)
    opt=adam(m.parameters(),PRE,w.device)
    path.mkdir(parents=True,exist_ok=True)
    write_json(path/'manifest.json',w.manifest())
    ev=Events(path)
    sync(w)
    start=time.monotonic()
    def train_one(i):
        ids=w.bank[w.stream[i]]
        opt.zero_grad(set_to_none=True)
        l=objective(m(ids[:,:-1]),ids)
        l.backward()
        opt.step()
        return l.detach()
    steps=4 if smoke else WARM
    for i in range(steps):
        l=train_one(i)
        if (i+1)%16==0 or i in [0,steps-1]:
            ev.log(i+1,(i+1)*TOKEN,TOKEN,float(l),PRE)
        if smoke and i==1:
            save_state(path/'resume.pt',dict(model=m.state_dict(),opt=opt.state_dict(),rng=store_rng(w.device),
                                            step=2,tokens=2*TOKEN,seed=w.seed))
            ev.close()
            branchloss=train_one(2)
            chk=[p.detach().clone() for p in m.parameters()]
            c=torch.load(path/'resume.pt',weights_only=True,map_location=w.device)
            m.load_state_dict(c['model'])
            opt.load_state_dict(c['opt'])
            assert c['tokens']==len(w.stream[:2])*BATCH*TARGETS and c['step']==2
            load_rng(c['rng'])
            ev=Events(path)
        if smoke and i==2:
            assert torch.equal(branchloss,l)
            assert all(torch.equal(a,b) for a,b in zip(chk,m.parameters()))
            ev.log(3,3*TOKEN,TOKEN,float(l),PRE)
    ev.close()
    n=steps*TOKEN
    assert w.bank[w.stream[:steps]].shape[0]*w.bank[w.stream[:steps]].shape[1]*(w.bank.size(1)-1)==n
    res=dict(step=steps,tokens=n,seed=w.seed,loss=float(l),seconds=time.monotonic()-start,
             scores=evaluate(m,w),events=check_events(path,steps,n),resumed=smoke)
    assert math.isfinite(res['loss'])
    save_state(path/'warm.pt',dict(model=m.state_dict(),opt=opt.state_dict(),rng=store_rng(w.device),step=steps,tokens=n,seed=w.seed))
    write_json(path/'warm.json',res)
    print('warm',w.seed,steps,res['scores']['old_acc'],res['scores']['macro_acc'],res['seconds'])
    return m

def setup(m,w,which):
    gate=torch.randn((4,WIDTH),generator=torch.Generator().manual_seed(w.seed+1400)).to(w.device)/math.sqrt(WIDTH)
    fixed=frozen_lut(m,w,gate,which)
    P=getattr(m.layers[1],which).weight
    U,S,V=basis(P)
    data,der=[],[]
    for idx in w.disc:
        ids=w.bank[idx]
        trace={}
        loss=objective(m(ids[:,:-1],trace=trace),ids)
        data.append(trace[which].detach()@V)
        der.append(dirder(torch.autograd.grad(loss,P)[0],U,V))
    selected,scores,_=library(S,torch.cat(data),torch.stack(der),seed=w.seed+31)
    dirs={k:sub(U,V,selected[k]) for k in DEFS}
    return dict(gate=gate,fixed=fixed,dirs=dirs,indices={k:selected[k].tolist() for k in DEFS},
                scores={k:v.cpu().tolist() for k,v in scores.items()},which=which)

class Manual:
    def __init__(self,m,setup,definition,mode,lr):
        self.p=(getattr(m.layers[1],setup['which']).weight,m.adapter.D)
        self.u,self.v=setup['dirs'][definition]
        self.mode=mode
        self.lr=lr
        self.alpha=self.p[0].new_tensor(.5)
        self.dhbar=self.p[0].new_zeros([])
        self.diff=None
        self.records=[]
    @torch.no_grad()
    def step(self,j):
        mode=self.mode
        w,D=self.p
        g=D.grad
        if j==1:
            err=float((w.grad-g.sum(0)).norm()/w.grad.norm().clamp_min(1e-16))
            assert err<1e-4,err
        a,b,c=parts(g,self.u,self.v)
        grad=self.alpha.new_tensor(0.)
        if mode=='learn':
            if self.diff is not None:
                grad=dot((w.grad,g),self.diff)
                self.dhbar=.95*self.dhbar+.05*grad.abs()
                self.alpha=(self.alpha-.02*(grad/(self.dhbar+1e-10)).clamp(-1,1)).clamp(0,1)
            self.diff=linear(add(b,a,-1),-self.lr)
        if mode=='a0':move=a
        elif mode=='a1':move=b
        elif mode=='half':move=linear(a,.5)
        elif mode=='cmatch':
            tmp=(a[0],a[1]+c)
            move=linear(tmp,length(a)/length(tmp).clamp_min(1e-15))
        elif mode=='equal':move=linear(b,length(a)/length(b).clamp_min(1e-15))
        elif mode=='shrink':move=linear(a,length(b)/length(a).clamp_min(1e-15))
        elif mode in ['learn','mid']:move=add(a,add(b,a,-1),self.alpha)
        else:raise ValueError(mode)
        if j==1 or j%16==0:
            h,x,z=partition(g,self.u,self.v)
            self.records.append(torch.stack([self.alpha,grad,length(a)*self.lr,length(b)*self.lr,
                          length(move)*self.lr,x.square().sum()/g.square().sum().clamp_min(1e-18),
                          c.norm()/x.norm().clamp_min(1e-18),h.square().sum()/g.square().sum().clamp_min(1e-18)]))
        w.add_(move[0],alpha=-self.lr)
        D.add_(move[1],alpha=-self.lr)
    def state(self):
        return dict(alpha=self.alpha,dhbar=self.dhbar,diff=self.diff,mode=self.mode,lr=self.lr,u=self.u,v=self.v)

def train_run(w,base,setup,root,form,definition,mode,lr,save=True,steps=MIX+REPLAY,trace_check=False,factory=None):
    m=copy.deepcopy(base)
    name=setup['which']
    u,v=setup['dirs'][definition]
    fixed=None
    control=None
    if factory is not None:
        opt=factory(m,w,setup,definition,mode,lr)
    elif form=='split':
        fixed=setup['fixed']
        m.adapter=Expert(name,setup['gate'],'full',u,v,False)
        control=Manual(m,setup,definition,mode,lr)
        other=[p for p in m.parameters() if p.requires_grad and all(p is not a for a in control.p)]
        opt=adam(other,ORDINARY_LR,w.device)
    else:
        if form!='dense':
            if form=='random':fixed=setup['fixed']
            module='full' if form in ('learned','random') else form
            m.adapter=Expert(name,setup['gate'],module,u,v,train_gate=(form!='random'))
        opt=adam([p for p in m.parameters() if p.requires_grad],lr,w.device)
    ev=Events(root)
    tok=TOKEN*steps
    # Same unperturbed model across all branches, verified on the first mini-batch.
    if trace_check:
        ids=w.bank[w.stream[WARM]]
        with torch.no_grad():
            a=m(ids[:,:-1],None if fixed is None else fixed[w.stream[WARM]])
            assert torch.equal(a,base(ids[:,:-1]))
    hist=[]
    first=evaluate(m,w,fixed)
    norm_trace=[]
    param=getattr(m.layers[1],name).weight
    sync(w)
    tic=time.monotonic()
    tr_sec=0.
    totals=torch.zeros(2,device=w.device)
    tim=tic
    for j in range(1,steps+1):
        idx=w.stream[WARM+j-1]
        ids=w.bank[idx]
        m.zero_grad(set_to_none=True)
        logits=m(ids[:,:-1],None if fixed is None else fixed[idx])
        loss=objective(logits,ids)
        loss.backward()
        with torch.no_grad():
            snap=(param.detach().clone(),m.adapter.D.detach().clone() if m.adapter else None)
        if control is not None:control.step(j)
        opt.step()
        with torch.no_grad():
            dw=param-snap[0]
            actual=dw.square().sum()
            if m.adapter:actual=actual+(m.adapter.D-snap[1]).square().sum()
            totals[0]+=actual.sqrt()
            totals[1]+=loss.detach()
        if j==1 or j%16==0 or j==steps:
            rowloss=float(loss.detach())
            extra={'layer_outside_lr':ORDINARY_LR} if form=='split' else None
            if factory is not None and len(opt.param_groups)>1:extra={'edited_branch_lr':opt.param_groups[1]['lr']}
            ev.log(j,j*TOKEN,TOKEN,rowloss,lr,extra=extra)
            norm_trace.append([j,rowloss,float(actual.sqrt())])
        if j%EVAL_EVERY==0 or j==steps:
            sync(w)
            tr_sec+=time.monotonic()-tim
            res=evaluate(m,w,fixed,j in [MIX,steps])
            res.update(step=j,tokens=j*TOKEN,seconds=tr_sec)
            hist.append(res)
            sync(w)
            tim=time.monotonic()
    ev.close()
    sync(w)
    dur=time.monotonic()-tic
    numeric=[x['old_acc']>=.95 and x['macro_acc']>=.7 for x in hist]
    confirm=next((v['tokens'] for j,v in enumerate(hist) if j and numeric[j] and numeric[j-1]),None)
    assert tok==w.stream[WARM:WARM+steps].numel()*(w.bank.size(1)-1)
    raw=dict(seed=w.seed,block=name,form=form,definition=definition,mode=mode,lr=lr,steps=steps,tokens=tok,
             warm_tokens=WARM*TOKEN,init=first,hist=hist,confirm=confirm,actual=norm_trace,wall=dur,train_s=tr_sec,
             total_move=float(totals[0]),mean_loss=float(totals[1]/steps),parameter_count=sum(p.numel()for p in m.parameters()),
             trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))
    if control:
        raw['mechanism_columns']=['alpha_state','hypergradient','norm0','norm1','proposed','x_fraction','dispersion','h_fraction']
        raw['mechanism']=torch.stack(control.records).cpu().tolist()
        err=max(abs(a[2]-b[4])/(a[2]+1.e-9)for a,b in zip(norm_trace,raw['mechanism']))
        raw['relative_realization_max']=err
    if save:
        save_state(root/'final.pt',dict(model=m.state_dict(),opt=opt.state_dict(),rng=store_rng(w.device),seed=w.seed,
               step=steps,tokens=tok,method=[name,form,definition,mode,lr],
               control=None if not control else control.state()))
    write_json(root/'result.json',raw)
    return raw

def smoke(out,rank,device):
    w=World(11021+rank,device)
    m=warm(w,out/'warm',True)
    s=setup(m,w,'o')
    for form,mode,lr in [('split','learn',.1),('learned','base',.001),('center','base',.001)]:
        q=out/form
        res=train_run(w,m,s,q,form,'S',mode,lr,steps=16,trace_check=True)
        check_events(q,16,TOKEN*16)
        x=torch.load(q/'final.pt',weights_only=True,map_location=device)
        assert x['step']==16 and x['tokens']==TOKEN*16
        print('check',form,res['mean_loss'],res.get('relative_realization_max'))
    write_json(out/'qualification.json',dict(pass_math=check_math(),verified=True))

FORMS=('dense','learned','random','compact','orth','center')
def plans(dev,lrs=None):
    if dev:
        for form in FORMS:
            for lr in ADAM:yield ('o',form,'S','plain',lr)
        for lr in SGD:
            for mode in ('a0','a1'):yield ('o','split','S',mode,lr)
        return
    for form in FORMS:yield ('o',form,'S','plain',lrs[form])
    for block in ('o','q'):
        if block=='q':yield (block,'learned','S','plain',lrs['learned'])
        for d in DEFS:
            for mode in ACTIONS:yield (block,'split',d,mode,lrs['split'])
            if d!='S' and block=='o':
                for form in ['compact','center']:yield (block,form,d,'plain',lrs[form])
    for block in ('v','k'):
        yield (block,'learned','S','plain',lrs['learned'])
        for mode in ('a0','a1','equal','learn'):yield (block,'split','S',mode,lrs['split'])
def name_for(plan):
    block,form,d,mode,lr=plan
    return f'{block}_{form}_{d}_{mode}_{lr:g}'
def select(path):
    assert (path/'DONE').is_file()
    values={}
    for plan in plans(True):
        _,form,_,_,lr=plan
        for r in range(4):
            x=json.loads((path/f'seed{12001+r}'/name_for(plan)/'result.json').read_text())
            assert x['tokens']==(MIX+REPLAY)*TOKEN and x['init']['old_acc']>=.95
            y=x['hist'][-1]
            values.setdefault(form,{}).setdefault(lr,[]).append(y['tail']+10*y['old'])
    lrs={form:min(z.keys(),key=lambda lr:(np.mean(z[lr]),lr)) for form,z in values.items()}
    return lrs,values
def work(root,out,rank,stage):
    tic=time.monotonic()
    dev=stage=='syndev'
    smoke(out/f'smoke{rank}',rank,'cuda')
    if stage=='synsmoke':return dict(smoke='ok')
    if dev:
        lrs,values=None,None
    else:
        lrs,values=select(root/('syndev-'+os.environ.get('DEV_VERSION',os.environ['ATTEMPT'])))
        write_json(out/f'choice{rank}.json',dict(grid=values,selected=lrs))
        print('selected',lrs)
    seed=(12001 if dev else 12151)+rank
    todo=list(plans(dev,lrs))
    # Same random order per arm family across datasets is not required for pairing. Rotate order across cards.
    todo=[todo[j] for j in np.random.default_rng(332+rank).permutation(len(todo))]
    p=out/f'seed{seed}'
    w=World(seed)
    m=warm(w,p/'pre')
    a=evaluate(m,w)
    assert a['old_acc']>=.95,a
    sources={}
    write_json(p/'order.json',todo)
    for j,plan in enumerate(todo):
        b,f,d,mode,lr=plan
        if b not in sources:
            sources[b]=setup(m,w,b)
            write_json(p/f'library_{b}.json',dict(indices=sources[b]['indices'],scores=sources[b]['scores']))
            save_state(p/f'bases_{b}.pt',{k:v for k,v in sources[b].items() if k in ('dirs','gate','fixed')})
        path=p/name_for(plan)
        x=train_run(w,m,sources[b],path,f,d,mode,lr,save=True,trace_check=True)
        assert abs(x['init']['tail']-a['tail'])<1.e-6
        if j==0:check_events(path,MIX+REPLAY,TOKEN*(MIX+REPLAY))
        print(seed,j+1,'of',len(todo),name_for(plan),round(x['hist'][-1]['tail'],5),round(x['wall'],2),
              's, elapsed',round(time.monotonic()-tic,2))
    return dict(seed=seed,n_arms=len(todo),init=a,arm_tokens=(MIX+REPLAY)*TOKEN)
