"""Post-training conditional compute on synthetic language. All scoring targets come from the original training stream."""
from pathlib import Path
import torch,numpy as np,pandas as pd
from torch.nn import functional as F
from world import *
from fold import Switch,MODES,fit_shared,fit_score
from syntax import make
from positions import ROOT,load,read,digest
from synthetic import evaluate,objective
from telemetry import write_json,save_state
import os,time,json,sys,multiprocessing as mp
V=ROOT/os.environ.get('FOLD_SYN','bypass-c1')
def gateset(w,m,block):
    # Teacher only reads the original first eight mixed training batches.
    batch=w.bank[w.stream[WARM:WARM+8].flatten()]
    assert batch.numel()==8*64*15
    t={}
    with torch.no_grad():m(batch[:,:-1],trace=t)
    a=m.adapter
    d=a.D.detach()
    gate=a.router.detach()
    xx=t[block].detach().contiguous()
    proj=getattr(m.layers[1],block)
    W=proj.weight.detach()
    C,mean,err,info=fit_shared(xx,d,gate)
    m.adapter=None
    m.requires_grad_(False)
    mem={}
    def intercept(module,args,out):
        assert torch.allclose(xx,args[0],atol=2e-5)
        y=F.linear(args[0],W+C).detach().requires_grad_(True)
        mem['v']=y
        return y
    h=proj.register_forward_hook(intercept)
    try:
        y=m(batch[:,:-1])
        adj=torch.autograd.grad(objective(y,batch,'sum'),mem['v'])[0]
    finally:h.remove()
    coef,cuts,z=fit_score(xx,adj,err,gate)
    return (W,d,gate,C,mean,coef,cuts),{**info,**z}
@torch.no_grad()
def certify(w,m,ja):
    words=w.bank[torch.arange(0,len(w.bank),12),:-1]
    assert words.shape==(64,TARGETS)
    teacher=m(words)
    ratio=float(ja.record.float().mean())
    alt=words.clone()
    alt[:,ANSWER+1:]=alt[:,ANSWER+1:].roll(1,0)
    leak=float((teacher[:,:ANSWER+1]-m(alt)[:,:ANSWER+1]).abs().max())
    out=[];kv=None
    for j in range(words.shape[1]):
        u,kv=m(words[:,j:j+1],past=kv,cache=True)
        out.append(u)
    incremental=torch.cat(out,1)
    err=float((incremental-teacher).abs().amax())
    num=int(incremental.argmax(-1).ne(teacher.argmax(-1)).sum())
    return dict(leak=leak,cached=err,flip=num,test_count=words.numel(),example_call_ratio=ratio)
def job(case):
    tag,seed,style,path,name,b,arm=case
    where=V/tag/f'seed{seed}'/style/name
    where.mkdir(parents=True)
    w=make(seed,style)
    assert read(path/'setting.json')['bank']==digest(w.text)
    old=read(path/name/'result.json')
    assert old['tokens']==688128
    m=load(path/name,b)
    with torch.no_grad():
        z=m(w.bank[:,:-1])
    st=time.monotonic()
    parameters,stats=gateset(w,m,b)
    seconds=time.monotonic()-st
    rows=[]
    info={}
    for mode in MODES:
        s=Switch(*parameters,mode,seed=seed*5+58)
        setattr(m.layers[1],b,s)
        rec=evaluate(m,w)
        if mode in ('merge','mean','top1'):
            frac=0. if mode!='top1'else 1.
            row=torch.full((TARGETS,),frac)
            weighted=frac
        else:
            mask=s.record.float().reshape(192,4,TARGETS)
            row=mask.mean((0,1))
            frac=float(row.mean())
            weighted=float(.975*mask[w.reg_t,:3].mean()+.025*(mask[w.rare_t,:3].mean((1,2))*w.prob_t).sum())
        marks={}
        if mode in ['full','all']:
            with torch.no_grad():
                err=float((m(w.bank[:,:-1])-z).abs().max())
                assert err<.001 and abs(rec['tail']-old['hist'][-1]['tail'])<.001,(name,err,rec['tail'])
                marks.update(precision=err)
        if mode=='fit50':
            test=certify(w,m,s)
            assert test['leak']<1e-4
            info.update(test)
            marks.update(test)
        q=dict(family=tag,seed=seed,style=style,arm=arm,mode=mode,cost=frac*(.5 if mode=='top1'else 1.),weighted=weighted*(.5 if mode=='top1'else 1.),
              **{'call'+str(i):float(v)for i,v in enumerate(row)},**rec,**marks,calibration_s=seconds,**{k:v for k,v in stats.items()if isinstance(v,(float,int))})
        rows.append(q)
    assert abs(rows[5]['cost']-rows[10]['cost'])<1e-5
    # Store the fitted state without duplicate expert weights or original checkpoint.
    save_state(where/'calibration.pt',dict(C=parameters[3],mean=parameters[4],coef=parameters[5],cuts=parameters[6]))
    write_json(where/'record.json',dict(path=str(path/name),stats=stats,rows=rows,cache=info))
    return len(rows)
def cases(tag):
    if tag=='s2':
        for i in range(13101,13117):
            p=ROOT/'newtest-r4'/f'seed{i}'
            for arm,b,name in [('read','o','read_x1'),('value','v','value_x8')]:yield tag,i,'normal',p,name,b,arm
    if tag=='s5':
        assert (ROOT/'syntax-c2/DONE').exists()
        for i in range(15101,15113):
            for style in ('normal','moved','late'):
                p=ROOT/'syntax-c2'/f'seed{i}'/style
                for arm,b,name in [('read','o','read_x1'),('value','v','value_x8')]:yield tag,i,style,p,name,b,arm
    if tag=='s3':
        assert (ROOT/'modtest-r6/DONE').exists()
        for i in range(14101,14117):
            p=ROOT/'modtest-r6'/f'seed{i}'
            for k,r in read(p/'order.json'):
                if k in ('value','read'):
                    name=k+('_%g_%g'%tuple(r))
                    if read(p/name/'qual.json')['primary']:yield tag,i,'normal',p,name,'v'if k=='value'else'o',k
if __name__=='__main__':
    torch.set_num_threads(1)
    tag=sys.argv[1];plans=list(cases(tag))
    assert len(plans)==(72 if tag=='s5'else 32)
    out=V/tag
    out.mkdir(parents=True)
    with mp.get_context('fork').Pool(int(os.environ.get('CPU_N','2')))as pool:
        a=list(pool.imap_unordered(job,plans))
    assert sum(a)==len(plans)*len(MODES)
    (out/'DONE').write_text(str(sum(a))+'\n')
    print(tag,len(plans),sum(a))
