"""Paired O-write methods, all trained by full-vocabulary next-token prediction."""
import time,os,json,copy,math
from pathlib import Path
import torch
import numpy as np
from novel import RoutedWrite,condition_dirs,attach,factory
from tiny import LM,WIDTH,Expert,objective
from synthetic import warm,adam,evaluate,train_run,setup,sync,TOKEN
from telemetry import write_json,save_state,store_rng,load_rng,Events,check_events
from world import World,MIX,REPLAY,WARM,BATCH,TARGETS,ANSWER,IDX,VOCAB

# source, shape, input definition. All other training settings are identical.
FAMS=dict(dense=('dense','dense','S'),read=('read','full','S'),value=('value','full','S'),
          prefix=('prefix','full','S'),readA=('read','adapt','S'),prefixA=('prefix','adapt','S'),
          readS=('read','fixed','S'),readC=('read','fixed','contrastread'),
          prefixC=('prefix','fixed','contrast'),prefixCA=('prefix','adapt','contrast'),
          plain=('prefix','fixed','plain'),fixedGate=('prefix','fixed','contrast'))
for k in ['S','F','E','T','RND']:FAMS['prefix'+k]=('prefix','fixed',k)
EXTRA=['dense','read','prefix','value','prefixS','readA','prefixC','prefixCA','plain']
RATES=[1,2,4,8]
LR=.001
def label(key,r):return key+'_x'+str(r)
def read(p):return json.loads(p.read_text())
def select(path):
    assert (path/'DONE').is_file()
    scores={}
    for key in FAMS:
        scores[key]={}
        for r in RATES:
            vals=[]
            for seed in range(13001,13005):
                res=read(path/f'seed{seed}'/label(key,r)/'result.json')
                assert res['tokens']==TOKEN*(MIX+REPLAY) and res['init']['old_acc']>=.95
                v=res['hist'][-1]
                vals.append(v['tail']+10*v['old'])
            scores[key][r]=vals
    return {k:min(RATES,key=lambda r:(np.mean(scores[k][r]),r))for k in scores},scores

def makeworld(seed,device,cond):
    w=World(seed,device,4096 if cond=='high'else 1024,variant='aligned' if cond=='aligned' else 'conflict')
    w.order=cond
    if cond=='reversed':
        # Same number of function words with permuted roles. Decode In as from, comma as now.
        # The first five tokens after bos change from 'In Finch , the nurse' to 'the nurse from Finch now'.
        w.text[:,:,1:6]=w.text[:,:,[4,5,1,2,3]]
        w.bank=torch.as_tensor(w.text.reshape(-1,TARGETS+1),device=device)
    return w
def annotate(w):
    x=w.manifest()
    x['ordering']=w.order
    if w.order=='reversed':
        x['words']=['from'if k=='In'else 'now'if k==','else k for k in VOCAB]
        x['sample']=[y.replace(' In ',' from ').replace(' , ',' now ')for y in x['sample']]
    return x
def configure(key,factor):
    source,form,d=FAMS[key]
    if source not in ['dense','value']:
        return factory(source,form,factor,freeze=(key=='fixedGate'))
    def make(m,w,s,definition,mode,lr):
        if source=='dense':
            p=m.layers[1].o.weight
            arms=[p]
            main=[a for a in m.parameters() if a is not p]
        else:
            main=list(m.parameters())
            a=Expert('v',s['gate'],'full',train_gate=True)
            m.adapter=a
            main+=[a.router]
            arms=[a.D]
        return adam([dict(params=main,lr=lr),dict(params=arms,lr=lr*factor)],lr,w.device)
    return make

def rebuild(base,w,ss,key,factor,path):
    m=copy.deepcopy(base)
    opt=configure(key,factor)(m,w,ss,FAMS[key][2],key,LR)
    c=torch.load(path,weights_only=True,map_location=w.device)
    m.load_state_dict(c['model'])
    opt.load_state_dict(c['opt'])
    assert c['tokens']==c['step']*TOKEN and c['seed']==w.seed
    return m,opt,c
def qualify(where,device,rank):
    w=makeworld(12951+rank,device,'normal')
    base=warm(w,where/'base',True)
    s=setup(base,w,'o')
    condition_dirs(base,w,s)
    arm='prefixC'
    a=copy.deepcopy(base)
    opt=configure(arm,4)(a,w,s,'contrast',arm,LR)
    log=Events(where/'step')
    def step(m,optimizer,j):
        optimizer.zero_grad(set_to_none=True)
        ids=w.bank[w.stream[j+WARM-1]]
        loss=objective(m(ids[:,:-1]),ids)
        loss.backward()
        optimizer.step()
        return loss.detach()
    for j in range(1,4):
        loss=step(a,opt,j)
        log.log(j,j*TOKEN,TOKEN,float(loss),LR)
        if j==2:
            save_state(where/'step'/'resume.pt',dict(model=a.state_dict(),opt=opt.state_dict(),rng=store_rng(w.device),
                                                    step=j,tokens=j*TOKEN,seed=w.seed))
    log.close()
    m,optimizer,c=rebuild(base,w,s,arm,4,where/'step'/'resume.pt')
    load_rng(c['rng'])
    repeated=step(m,optimizer,3)
    assert torch.equal(loss,repeated)
    assert all(torch.equal(p,q)for p,q in zip(m.parameters(),a.parameters()))
    info=check_events(where/'step',3,3*TOKEN)
    stat=deployment(m,w,time_it=False)
    assert stat['prefix_diff']<1.e-4 and stat['max_diff']<.001
    info.update(resumed=True,loss=float(repeated),cache=stat)
    write_json(where/'checks.json',info)
    print('qualified',rank,info)

@torch.no_grad()
def deployment(m,w,time_it=False):
    m.eval()
    a=m.adapter
    ids=w.bank[:64,:-1]
    ref=m(ids)
    alt=ids.clone()
    alt[:,ANSWER+1:]=alt[:,ANSWER+1:].roll(4,0)
    mask=(m(alt)-ref)[:,:ANSWER+1].abs().max().item()
    if a is not None:a.compile_weights()
    sparse=m(ids)
    def cache_seq(count):
        if isinstance(a,RoutedWrite):
            a.inc=False
            a.state=None
        pre,cache=m(ids[:,:count],cache=True)
        ans=[pre]
        if isinstance(a,RoutedWrite):a.inc=True
        for j in range(count,TARGETS):
            pred,cache=m(ids[:,j:j+1],cache=True,past=cache)
            ans.append(pred)
        if isinstance(a,RoutedWrite):a.inc=False
        return torch.cat(ans,1)
    steps=cache_seq(1)
    multi=cache_seq(7)
    def acc(other):return int((other.argmax(-1)!=ref.argmax(-1)).sum())
    vals=dict(prefix_diff=mask,sparse_max=float((sparse-ref).abs().max()),
              max_diff=float((steps-ref).abs().max()),prefill_max=float((multi-ref).abs().max()),
              sparse_arg=acc(sparse),step_arg=acc(steps),prefill_arg=acc(multi),positions=ref.shape[0]*ref.shape[1],
              mean_diff=float((steps-ref).abs().mean()),cache_len=TARGETS)
    if time_it:
        if w.device=='cuda':torch.cuda.reset_peak_memory_stats()
        for label,run,it,toks in [('full',lambda:m(ids),32,ids.numel()),('step',lambda:cache_seq(1),4,ids.numel())]:
            for _ in range(3):run()
            timed=[]
            for _ in range(5):
                sync(w)
                tm=time.monotonic()
                for _ in range(it):run()
                sync(w)
                timed.append((time.monotonic()-tm)/it)
            vals[label+'_tps']=float(toks/np.median(timed))
            vals[label+'_s']=timed
        if w.device=='cuda':vals['local_peak']=torch.cuda.max_memory_allocated()
    if a is not None:a.deploy=False
    return vals

@torch.no_grad()
def diagnose(m,w):
    # Counterfactual only. Reassign the gate among jobs in other towns. Never used for optimization.
    a=m.adapter
    if not isinstance(a,RoutedWrite):return {}
    baseline=evaluate(m,w)
    p=a.gates.clone()
    main=['old','tail','macro_acc','unseen','old_acc','general']
    def score():
        res=evaluate(m,w)
        return {k:res[k] for k in main}
    # Average gate per relative token, across legitimate training wordings. Further counterfactuals use only held predictions.
    q=p.reshape(12,16,4,TARGETS,4)
    posmean=q[:,:,:3].mean((0,1,2),keepdim=True)
    a.intervene=posmean.expand_as(q).reshape_as(p)
    fixed=score()
    a.intervene=p.new_zeros(p.shape)
    off=score()
    a.intervene=q.roll(1,0).reshape_as(p)
    other=score()
    a.intervene=q[:,:,[1,2,0,3]].reshape_as(p)
    wording=score()
    a.intervene=None
    return dict(normal={k:baseline[k] for k in main},mean=fixed,off=off,swap=other,wording=wording)

def run_set(out,seed,cond,dev,best,device,rank):
    tic=time.monotonic()
    w=makeworld(seed,device,cond)
    p=out/f'seed{seed}' if cond=='normal' else out/cond/f'seed{seed}'
    b=warm(w,p/'pre')
    write_json(p/'setting.json',annotate(w))
    if cond=='reversed':write_json(p/'pre'/'manifest.json',annotate(w))
    first=evaluate(b,w)
    assert first['old_acc']>=.95
    ss=setup(b,w,'o')
    vals=condition_dirs(b,w,ss)
    write_json(p/'library.json',dict(eigen=vals,indices=ss['indices']))
    save_state(p/'bases.pt',{k:v for k,v in ss.items() if k in ['gate','dirs']})
    vs=setup(b,w,'v')
    if dev:plans=[(k,r)for k in FAMS for r in RATES]
    elif cond=='normal':
        plans=[(k,best[k])for k in FAMS]
        for k in ['read','value','prefix','readA','prefixA','prefixS','plain','readC','fixedGate','prefixCA']:
            if (k,best['prefixC']) not in plans:plans.append((k,best['prefixC']))
    else:plans=[(k,best[k])for k in EXTRA]
    plans=[plans[j]for j in np.random.default_rng(991+seed).permutation(len(plans))]
    write_json(p/'order.json',plans)
    for j,(key,r) in enumerate(plans):
        path=p/label(key,r)
        s=ss if key!='value'else vs
        y=train_run(w,b,s,path,'new',FAMS[key][2],label(key,r),LR,trace_check=True,factory=configure(key,r))
        assert abs(y['init']['tail']-first['tail'])<1e-6
        if j==0:check_events(path,MIX+REPLAY,TOKEN*(MIX+REPLAY))
        if not dev:
            m,_,c=rebuild(b,w,s,key,r,path/'final.pt')
            assert c['tokens']==TOKEN*(MIX+REPLAY)
            reread=evaluate(m,w)
            assert abs(reread['tail']-y['hist'][-1]['tail'])<.0001
            meta=dict(diagnostic=diagnose(m,w),factor=r,block_step=LR*r,form=key,cond=cond)
            if cond=='normal' and r==best[key]:
                meta['deployment']=deployment(m,w,seed<=13104 and key in ['dense','read','readA','prefixC','prefix','prefixCA'])
            write_json(path/'qual.json',meta)
            del m,c
        print(seed,cond,j+1,'of',len(plans),label(key,r),round(y['hist'][-1]['tail'],5),
              'elapsed',round(time.monotonic()-tic,2))
    return len(plans)
def work(root,out,rank,stage):
    device='cuda'
    qualify(out/f'smoke{rank}',device,rank)
    dev=stage=='newdev'
    if dev:
        best=None
        jobs=[(13001+rank,'normal')]
    else:
        best,values=select(root/('newdev-'+os.environ.get('RDEV_VERSION',os.environ['ATTEMPT'])))
        write_json(out/f'choice{rank}.json',dict(rates=best,scores=values))
        print('chosen',best)
        if stage=='newtest':jobs=[(13101+rank+4*j,'normal')for j in range(4)]
        else:jobs=[(13101+rank+4*j,cond) for cond in ['high','reversed','aligned']for j in range(2)]
    n=sum(run_set(out,seed,cond,dev,best,device,rank) for seed,cond in jobs)
    return dict(narm=n,jobs=jobs,per_arm=(MIX+REPLAY)*TOKEN,rate=best)

if __name__=='__main__':
    root=Path(os.environ['ROOT'])
    qualify(root/'cpu_newsmoke1','cpu',0)
    w=makeworld(12951,'cpu','reversed')
    print(annotate(w)['sample'])
