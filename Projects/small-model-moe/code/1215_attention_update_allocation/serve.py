"""N5. Calibrate frozen Attention, then measure full-vocabulary held-out NTP, KV-cache fidelity and isolated projection latency."""
from pathlib import Path
import os,time,math,json,numpy as np,torch
from torch import nn
from torch.nn import functional as F
from qwen import Model,load_doc,qa_bank,query_rows,portion
from ntp import token_groups
from native import read,label
from fold import Switch,MODES,fit_shared,fit_score,speed
from harden import Harden,gains
from calibrate import Scaled,GRID,choose
from telemetry import save_state,write_json
def unit(W):
    linear=nn.Linear(W.size(-1),W.size(0),bias=False,device='meta')
    linear.weight=nn.Parameter(W.detach(),requires_grad=False)
    return linear
def setproj(m,b,z):
    setattr(m.att,b+'_proj',z)
def parts(c):
    for j in range(0,len(c['h']),8):yield portion(c,j,j+8)
@torch.no_grad()
def data_x(m,b,batch):
    res=[]
    handle=getattr(m.att,b+'_proj').register_forward_hook(lambda l,a,v:res.append(a[0].detach()))
    try:
        for d in parts(batch):
            h=d['h']
            pos,rot=m.rot(h)
            m.run_layers(h,[m.layers[m.i]],pos,rot)
    finally:handle.remove()
    x=torch.cat(res).contiguous()
    assert x.shape[:2]==batch['y'].shape
    return x
def calibrate(m,b,batch,W,D,route):
    ts=time.monotonic()
    x=data_x(m,b,batch)
    C,mu,err,stats=fit_shared(x,D,route)
    layer=getattr(m.att,b+'_proj')
    active=[]
    def hook(l,args,out):
        y=F.linear(args[0],W+C).detach().requires_grad_(True)
        active.append(y)
        return y
    h=layer.register_forward_hook(hook)
    adj=[]
    try:
        for d in parts(batch):
            L=m.loss(d)[0].sum()
            adj.append(torch.autograd.grad(L,active.pop())[0])
    finally:h.remove()
    coeff,cuts,info=fit_score(x,torch.cat(adj),err,route)
    par=(W,D,route,C,mu,coeff,cuts)
    extra=gains(x,par)
    return par,{**stats,**info,**extra,'sec':time.monotonic()-ts},x[:8].clone()
@torch.no_grad()
def test_cache(m,tok,adapter):
    from transformers.cache_utils import DynamicCache
    ids=torch.as_tensor(tok[:2,:-1],device=m.device)
    x=m.embed[ids]
    pos,rot=m.rot(x)
    hidden=m.run_layers(x,m.layers,pos,rot)
    orig=F.linear(m.norm(hidden),m.embed)
    if getattr(adapter,'record',None)is not None:full=adapter.record.clone()
    else:full=None
    cache=DynamicCache(config=m.config)
    outputs=[];choices=[]
    for j in range(x.shape[1]):
        z=x[:,j:j+1]
        r=pos[:,j:j+1]
        st=m.rope(z,r)
        for layer in m.layers:
            z=layer(z,position_embeddings=st,position_ids=r,attention_mask=None,past_key_values=cache,cache_position=r[0])
        if full is not None:choices.append(adapter.record.clone())
        outputs.append(z)
    y=F.linear(m.norm(torch.cat(outputs,dim=1)),m.embed)
    n=int(cache.get_seq_length(m.i))
    assert n==x.size(1)
    err=float((y-orig).abs().max())
    flip=int((y.argmax(-1)!=orig.argmax(-1)).sum())
    changed=int((torch.cat(choices,1)!=full).sum())if full is not None else 0
    return dict(maxlogit=err,top_flip=flip,mask_flip=changed,targets=ids.numel(),cache_len=n)
@torch.no_grad()
def serve(m,b,adapter,d):
    setproj(m,b,adapter)
    saved=[];masks=[]
    for h in parts(d):
        saved.append(m.loss(h)[0].double())
        if getattr(adapter,'record',None)is not None:masks.append(adapter.record)
    ce=torch.cat(saved)
    assert torch.isfinite(ce).all()
    return ce,torch.cat(masks) if masks else None
@torch.no_grad()
def pick(m,b,par,dev):
    a={}
    for k in (1,2):
        scores=[]
        for g in GRID:
            fn=Scaled(*par[:3],k,g)
            scores.append(float(serve(m,b,fn,dev)[0].mean()))
        a[str(k)]=dict(grid=GRID,ce=scores,gain=GRID[choose(scores)])
    return a
def methods(par,ex,choices,baseline):
    yield 'dense',unit(baseline),0
    for key in MODES:
        yield key,Switch(*par,key,seed=2512),0 if key in ('merge','mean')else 1 if key=='top1'else 2
    for key in ['scaled1','scaled2','beta2','beta4','gap50']:
        yield key,Harden(par,ex,key),1 if key=='scaled1'else 2
    for k in (1,2):
        g=choices[str(k)]['gain']
        yield 'cal'+str(k),Scaled(*par[:3],k,g)if g else unit(par[0]),k if g else 0
@torch.no_grad()
def additional(m,b,par,dev,base,initial):
    W,D,gate,C=par[:4]
    opts={
       'densecal':lambda r:unit(r*base),
       'incdense':lambda r:unit(initial+r*(base-initial)),
       'wholecal':lambda r:Scaled(W*r,D,gate,2,r),
       'mergecal':lambda r:unit(W+r*C)
    }
    extra={};fn=[]
    for key,make in opts.items():
        values=[float(serve(m,b,make(r),dev)[0].mean())for r in GRID]
        g=GRID[choose(values)]
        extra[key]=dict(gain=g,ce=values,grid=GRID)
        fn.append((key,make(g),2 if key=='wholecal'and g else 0))
    return extra,fn
def work(root,out,rank,stage):
    stem=root/os.environ.get('FULL_NATIVE','large-r6')
    assert (stem/'DONE').is_file()
    p=out/f'stream{rank}'
    p.mkdir()
    path=stem/f'stream{rank}'
    rates=read(path/'choice.json')['rates']
    train,t=load_doc(root,'build',256,8192+2048*rank)
    valid,v=load_doc(root,'fresh',256,15360+256*rank)
    dev,d=load_doc(root,'sae_dev',64,2560+64*rank)
    _,a=load_doc(root,'fresh',32,strata=True)
    assert set(v).isdisjoint(set(a.flatten())|set(t)|set(d))
    assert t.tolist()==read(path/'manifest.json')['train'][:256]
    m=Model('o')
    native=m.verify(load_doc(root,'sae_dev',2)[0])
    batch=m.data(train)
    calib=m.data(dev)
    val=m.data(valid)
    masks=token_groups(root,valid,m.device)
    bank=qa_bank(root)
    qa={f'{key}_{o}':m.qa(query_rows(bank,key,rank+4,o))for key in ('common_eval','tail_eval')for o in [0,1]}
    with torch.no_grad():initial=torch.cat([m.loss(h)[0].double()for h in parts(val)])
    np.save(p/'initial.npy',initial.cpu().numpy())
    np.savez(p/'mask.npz',**{k:z.cpu().numpy() for k,z in masks.items()})
    write_json(p/'data.json',dict(train=t.tolist(),test=v.tolist(),gain=d.tolist(),check=native,rates=rates))
    for model_name,base_name,b in [('value','valueDense','v'),('read','dense','o')]:
        layer=getattr(m.att,b+'_proj')
        def loadstate(key):
            src=path/label(key,rates[key])
            z=torch.load(src/'final.pt',map_location=m.device,weights_only=True)
            assert z['tokens']==131072 and z['arm']==key and z['rank']==rank and z['step']==256
            return z['state']
        z=loadstate(model_name);base=loadstate(base_name)
        W=layer.weight.detach()+z['W']
        D=z['B'];gate=z['gate']
        assert len(z)==3 and D.shape==(4,*W.shape)
        pars,ex,sample=calibrate(m,b,batch,W,D,gate)
        choices=pick(m,b,pars,calib)
        extra,functions=additional(m,b,pars,calib,base['W']+layer.weight.detach(),layer.weight.detach())
        choices.update(extra)
        save_state(p/(b+'_coeff.pt'),dict(C=pars[3],mean=pars[4],coef=pars[5],cuts=pars[6],extra=ex,choices=choices,model=model_name,source=str(path/label(model_name,rates[model_name]))))
        # Verify full Top-2 on independent new text against a conventional additive forward.
        setproj(m,b,layer)
        orig_block=m.block
        m.block=layer
        with torch.no_grad():
            ref=torch.cat([m.loss(h,(z['W'],D),gate)[0].double()for h in parts(val)])
        m.block=orig_block
        rows=[];arr={}
        for key,fn,n in list(methods(pars,ex,choices,base['W']+layer.weight.detach()))+functions:
            tic=time.monotonic()
            ce,bits=serve(m,b,fn,val)
            dx=float((ce-ref).abs().max())
            if key in ('full','all'):assert dx<.002,(b,key,dx)
            values={k:float(ce[u].mean()) for k,u in masks.items()}
            mask=(bits if key not in ('dense','full','all','mean','merge','top1','scaled1','scaled2','beta2','beta4','cal1','cal2','wholecal','densecal','incdense','mergecal')else None)
            frac=0 if n==0 else 1. if mask is None else float(mask.float().mean())
            if mask is not None:arr[key+'_active']=mask.cpu().numpy()
            arr[key]=ce.cpu().numpy()
            if key in ('fit50','fit25','rand50','rand25'):
                assert bits.dtype==torch.bool
            met=dict(arm=model_name,mode=key,elapsed=time.monotonic()-tic,call=frac,expert_count=n*frac,max_change=dx,**values)
            for h,ds in qa.items():
                with torch.no_grad():
                    q=m.loss(ds)[0]
                    assert q.numel()==8
                    arr[key+'_'+h]=q.cpu().numpy()
                    met[h]=float(q.double().mean())
            if key in ('dense','full','all','top1','fit50','gap50','cal1','cal2','merge','mergecal'):
                met['verification']=test_cache(m,valid,fn)
                met['prefill']=speed(fn,sample)
                met['decode']=speed(fn,sample[:,:1].contiguous())
            print(rank,b,key,round(values['all'],7),round(frac,4),round(met['elapsed'],2),flush=True)
            rows.append(met)
        setproj(m,b,layer)
        from same_word import compare
        compare(m,b,pars,data_x(m,b,batch),train,valid,v,val,ref,rank,p)
        np.savez(p/(b+'_raw.npz'),**arr)
        write_json(p/(b+'_stats.json'),dict(rows=rows,calibration=ex,choices=choices,shape=list(W.shape)))
    return dict(arms=len(rows)*2,train=t.size*64,cal=d.size*64,test=v.size*64)
if __name__=='__main__':
    from attention_inputs import hide_unavailable_extensions
    hide_unavailable_extensions()
    root=Path(os.environ['ROOT'])
    m=Model('o',device='cpu')
    ids,_=load_doc(root,'sae_dev',8,2260)
    batch=m.data(ids)
    for b in ['v','o']:
        old=getattr(m.att,b+'_proj')
        torch.manual_seed(123412)
        W=old.weight
        D=torch.randn((4,*W.shape))*.0001
        gate=torch.randn(4,W.shape[-1])/math.sqrt(W.shape[-1])
        par,info,x=calibrate(m,b,batch,W,D,gate)
        # Reduced fixture checks path mechanics only.
        choices={str(k):{'gain':1.125}for k in (1,2)}
        for key,fn,n in methods(par,info,choices,W):
            if key not in ('full','top1','all','fit50','gap50','cal1'):continue
            out,mask=serve(m,b,fn,batch)
            if key=='full':first=out
            if key=='all':assert (first-out).abs().max()<.002
            if key in ('cal1','fit50'):print(b,key,test_cache(m,ids[:,:10],fn),flush=True)
        setproj(m,b,old)
