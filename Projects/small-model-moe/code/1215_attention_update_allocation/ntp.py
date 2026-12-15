"""Short full-vocabulary DCLM NTP on the native Qwen3 L19 output map, fixed remaining network."""
import time,os,json,itertools,math,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from qwen import Model,load_doc,qa_bank,query_rows,portion
from split import DEFS,partition,parts,length,dot,add,linear,proposal,check_math
from telemetry import save_state,write_json,Events,check_events,store_rng,load_rng
from real import load_bases,evaluate as eval_qa

BATCH=8
INC=BATCH*64
ADAM=(1e-5,1e-4,5e-4)
SGD=(.003,.03,.3)
FORMS=('dense','learned','random','compact','orth','center')
METHODS=('a0','a1','equal','shrink','mid','learn','cmatch')
def schedule(test=False,lr=None):
    for form in FORMS:
        for v in (ADAM if not test else (lr[form],)):yield form,'S','plain',v
    for mode in (('a0','a1') if not test else METHODS):
        for d in (('S',) if not test else DEFS):
            for v in (SGD if not test else (lr['split'],)):yield 'split',d,mode,v
    if test:
        yield 'denseSGD','S','plain',lr['split']
        yield 'learnedSGD','S','plain',lr['split']
        for form in ('compact','center'):
            for d in ('F','E','T','RND'):yield form,d,'plain',lr[form]
def label(plan):
    f,d,o,v=plan
    return f'{f}_{d}_{o}_{v:g}'
def choose(root):
    assert (root/'DONE').is_file()
    rows={}
    for plan in schedule():
        f,_,_,v=plan
        for i in range(4):
            x=json.loads((root/f'stream{i}'/label(plan)/'result.json').read_text())
            assert x['tokens']==64*INC
            rows.setdefault(f,{}).setdefault(v,[]).append(x['hist'][-1]['all'])
    return {f:min(z.keys(),key=lambda a:(np.mean(z[a]),a))for f,z in rows.items()},rows

def token_groups(root,tok,device):
    a=np.load(root/'inputs/input_sae_fit.npz')['qwen3']
    freq=np.bincount(a[:,:64].flatten(),minlength=151936)
    # Within-document repeat at the prediction, using the prefix only as reference.
    y=tok[:,1:]
    seen=(tok[:,:-1][:,None,:]==y[:,:,None])&np.tri(64,dtype=bool)[None]
    counts=freq[y]
    masks={'all':counts>=0,'unseen':counts==0,'rare':(counts>0)&(counts<20),
         'mid':(counts>=20)&(counts<1000),'high':counts>=1000,'repeat':seen.any(-1)}
    assert sum(int(masks[k].sum())for k in ['unseen','rare','mid','high'])==y.size
    return {k:torch.tensor(v,device=device) for k,v in masks.items()}
@torch.no_grad()
def evaluate(m,val,params,g,mask,panels=None):
    vals=[]
    for j in range(0,len(val['h']),BATCH):
        l,_=m.loss(portion(val,j,j+BATCH),params,g)
        vals.append(l.detach())
    ce=torch.cat(vals).double()
    assert ce.isfinite().all()
    means={k:float(ce[v].mean()) if v.any() else None for k,v in mask.items()}
    means['docs']=ce.mean(1).tolist()
    if 'rare' in mask:means['rare_docs']=(ce*mask['rare']).sum(1).tolist()
    if panels:
        qa=eval_qa(m,panels,params,g,diag=False)
        means['qa']={k:dict(first=np.mean(v['nll']),gap=np.mean(v['gap']),pair_acc=float((np.array(v['gap'])>0).mean()),
                             top1=np.mean(v['top1']))for k,v in qa.items()}
    return means,ce.cpu().numpy()
def run(m,dirs,train,val,panels,mask,plan,p,rank,tiny=False):
    form,d,mode,lr=plan
    m.u,m.v=dirs[d]
    m.form=form
    steps=len(train['h'])//BATCH
    device=m.device
    params,g=m.initial(True,expert=not form.startswith('dense'),gate_seed=121519+rank)
    if form in ('compact','orth','center'):
        params=(params[0],torch.zeros((4,1024,m.v.shape[1]),device=device,requires_grad=True))
    if form in ('learned','compact','orth','center','learnedSGD'):g.requires_grad_(True)
    trainable=[a for a in (*params,g) if a is not None and a.requires_grad]
    use_adam=form in FORMS
    opt=torch.optim.AdamW(trainable,lr=lr,betas=(.9,.95),weight_decay=0.,fused=(device=='cuda')) if use_adam else None
    alpha=torch.tensor(.5,device=device)
    dhbar=torch.zeros_like(alpha)
    diff=None
    ev=Events(p)
    history,metrics=[],[]
    if device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    begin=start
    train_s=0.
    denom=sum(x.numel() for x in trainable)
    def state(step):
        return dict(shared=params[0].detach(),D=None if params[1] is None else params[1].detach(),gate=g.detach(),
                    step=step,tokens=step*INC,rank=rank,plan=plan,opt=None if opt is None else opt.state_dict(),
                    alpha=alpha,dhbar=dhbar,diff=diff,rng=store_rng(device),u=m.u,v=m.v)
    def train_step(j):
        nonlocal diff,dhbar,alpha
        data=portion(train,(j-1)*BATCH,j*BATCH)
        for t in trainable:t.grad=None
        loss,aux=m.loss(data,params,g,grab=True)
        obj=loss.mean()
        obj.backward()
        with torch.no_grad():
            rec=dict(loss=obj.detach(),wgrad=params[0].grad.norm())
            if params[1] is not None:
                p0=aux['p'].reshape(-1,4)
                rec.update(load0=p0[:,0].mean(),load1=p0[:,1].mean(),load2=p0[:,2].mean(),load3=p0[:,3].mean(),
                           gate_self=p0.square().sum(1).mean(),gate_cross=p0.mean(0).square().sum())
            old=[t.detach().clone() for t in params if t is not None]
            if form=='split':
                gw,ge=[t.grad for t in params]
                residual=(gw-ge.sum(0)).norm()/gw.norm().clamp_min(1.e-12)
                if j==1:assert residual<1e-4,float(residual)
                h,x,z=partition(ge,m.u,m.v)
                a,b,c=parts(ge,m.u,m.v)
                if mode=='learn':
                    dh=alpha.new_zeros([])
                    if diff is not None:
                        dh=dot((gw,ge),diff)
                        dhbar=.95*dhbar+.05*dh.abs()
                        alpha=(alpha-.02*(dh/(dhbar+1.e-10)).clamp(-1,1)).clamp(0,1)
                    diff=linear(add(b,a,-1),-lr)
                    rec.update(alpha=alpha,hypergrad=dh)
                change=proposal(ge,m.u,m.v,mode,alpha)
                rec.update(norm0=length(a)*lr,norm1=length(b)*lr,proposed=length(change)*lr,
                           relative_grad=residual,xenergy=x.square().sum()/ge.square().sum().clamp_min(1.e-18),
                           xcontrast=c.norm()/x.norm().clamp_min(1.e-12))
                for t,v in zip(params,change):t.add_(v,alpha=-lr)
            elif opt is None:
                for t in trainable:t.add_(t.grad,alpha=-lr)
            else:opt.step()
            rec['step_norm']=length([x-y for x,y in zip(params,old)])
            rec['param_norm']=length([x for x in params if x is not None])
            vals=torch.stack(list(rec.values())).tolist()
            assert np.isfinite(vals).all()
            return dict(zip(rec,vals))
    for j in range(1,steps+1):
        rec=train_step(j)
        if tiny and j==2:
            save_state(p/'resume.pt',state(j))
            extra=train_step(3)
            after=[t.detach().clone() for t in trainable]
            saved=torch.load(p/'resume.pt',map_location=device,weights_only=True)
            with torch.no_grad():
                for t,var in zip((*params,g),('shared','D','gate')):
                    if t is not None:t.copy_(saved[var])
            if opt is not None:opt.load_state_dict(saved['opt'])
            alpha,dhbar,diff=saved['alpha'],saved['dhbar'],saved['diff']
            load_rng(saved['rng'])
            ev.close()
            ev=Events(p)
            assert saved['step']==2 and saved['tokens']==2*INC
        if tiny and j==3:
            assert abs(extra['loss']-rec['loss'])<1.e-6
            assert all(torch.allclose(t,q,atol=1.e-7,rtol=1.e-5)for t,q in zip(trainable,after))
        ev.log(j,j*INC,INC,rec['loss'],lr)
        metrics.append(rec)
        if j in (steps,64):
            if device=='cuda':torch.cuda.synchronize()
            train_s+=time.monotonic()-begin
            measures,ce=evaluate(m,val,params,g,mask,panels)
            measures.update(step=j,tokens=j*INC)
            history.append(measures)
            if j==steps:np.save(p/'eval.npy',ce)
            begin=time.monotonic()
    ev.close()
    # At the final update, save the full mutable state, including parent pointers via the stream manifest.
    record={'arm':list(plan),'n_parameters':denom,'steps':steps,'tokens':steps*INC,'hist':history,
            'trace':metrics,'time':time.monotonic()-start,'train_s':train_s,
            'peak':torch.cuda.max_memory_allocated()if device=='cuda'else 0}
    assert train['y'].numel()==steps*INC
    save_state(p/'final.pt',state(steps))
    write_json(p/'result.json',record)
    return record

def ntp_test(root,out,rank,stage):
    test=stage=='ntp'
    m=Model('o')
    prior=root/os.environ.get('REP_VERSION','rep-r2')
    dims=load_bases(prior/'basis_o.pt')
    tok,_=load_doc(root,'sae_dev',2)
    smoke=m.verify(tok)
    p=out/f'stream{rank}'
    p.mkdir()
    sample=m.data(load_doc(root,'sae_dev',4*BATCH,offset=2020)[0])
    probe=portion(sample,0,BATCH)
    for k in ('split','learned'):
        q=p/('smoke_'+k)
        run(m,dims,sample,probe,None,{'all':torch.ones_like(probe['y'],dtype=torch.bool)},
            (k,'S','learn' if k=='split' else 'plain',.03 if k=='split'else 1e-5),q,rank,True)
        check_events(q,4,4*INC)
    print('NTP smoke',rank,smoke)
    if test:
        rates,curve=choose(root/('ntpdev-'+os.environ.get('NDEV_VERSION',os.environ['ATTEMPT'])))
        write_json(p/'choice.json',dict(selected=rates,grid=curve))
        size,off,valid,vnum,voff=1024,2048+rank*1024,'replicate',128,128*rank
    else:
        rates=None
        size,off,valid,vnum,voff=512,rank*512,'sae_dev',64,512+64*rank
    train_ids,docs=load_doc(root,'build',size,off)
    test_ids,testdocs=load_doc(root,valid,vnum,voff)
    assert not set(docs)&set(testdocs)
    train=m.data(train_ids)
    val=m.data(test_ids)
    panels={}
    if test:
        bank=qa_bank(root)
        for s in ['common_eval','tail_eval']:
            for order in (0,1):panels[f'{s}_o{order}']=m.qa(query_rows(bank,s,rank+4,order))
    mask=token_groups(root,test_ids,m.device)
    start,ce=evaluate(m,val,None,None,mask,panels)
    np.save(p/'start.npy',ce)
    np.savez(p/'mask.npz',**{k:v.cpu().numpy() for k,v in mask.items()})
    configs=list(schedule(test,rates))
    configs=[configs[i] for i in np.random.default_rng(91+rank).permutation(len(configs))]
    write_json(p/'manifest.json',dict(seed=121519+rank,train=docs.tolist(),validation=testdocs.tolist(),valid_source=valid,
        masks={k:int(v.sum()) for k,v in mask.items()},start=start,train_count=train_ids.size//65*64,plans=configs,
        parent='model_qwen3_0p6b_base_official_a5',layer=19,projection='o_proj',directions=str(prior/'basis_o.pt')))
    for j,plan in enumerate(configs):
        result=run(m,dims,train,val,panels,mask,plan,p/label(plan),rank)
        if j==0:check_events(p/label(plan),size//BATCH,size*64)
        print(rank,j+1,'of',len(configs),label(plan),result['hist'][-1]['all'],round(result['train_s'],3),result['peak'])
    return dict(arms=len(configs),steps=size//BATCH,tokens_per_arm=size*64,eval_tokens=vnum*64,initial=start['all'])
