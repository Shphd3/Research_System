"""Conditional feature scaling inside attention output. Independent training worlds and inference tests."""
import os,time,math,copy,json
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from s2 import makeworld,annotate,read,deployment,diagnose
from novel import RoutedWrite
from synthetic import train_run,warm,setup,adam,evaluate,TOKEN
from tiny import Expert,objective,gain,WIDTH
from world import BATCH,TARGETS,WARM,MIX,REPLAY
from telemetry import write_json,save_state,Events,store_rng,load_rng,check_events
from split import basis,dense_gates,delta
# (routing signal, modulation, rank). Zero rank denotes full.
FAMILIES={'dense':('none','none',0),'read':('read','none',0),'value':('value','none',0),
        'prefix':('prefix','none',0),'rank':('read','none',16),'preRank':('prefix','none',16),
        'preMul':('prefix','prefix',16),'readMul':('prefix','read',16),'wordMul':('prefix','word',16),
        'preAdd':('prefix','add',16),'preMul8':('prefix','prefix',8),'preRank8':('prefix','none',8),
        'readGateMul':('read','prefix',16),'preSham':('prefix','zero',16)}
FAMILIES.update(vRank=('read','none',16),vMul=('read','prefix',16),vFixed=('read','none',0))
V_ARMS=('value','vRank','vMul','vFixed')
GRID=[(u,v)for u in [.00025,.001]for v in [.001,.004,.008]]
def label(arm,rates):return arm+('_%g_%g'%tuple(rates))
class ContextWrite(RoutedWrite):
    def __init__(self,s,source,form,r):
        u,v=s['dirs']['S16' if r==16 else 'S']
        super().__init__(s['gate'],source,'adapt'if r else 'full',v)
        self.kind_cond=form
        self.mstate=None
        self.shift=None
        if form!='none':
            self.M=nn.Parameter(v.new_zeros(r,WIDTH))
    def mod(self,x):
        k=self.kind_cond
        if k=='none':return None
        if k=='read':s=F.linear(gain(x),self.M)
        elif k in ['word','zero']:s=F.linear(self.context,self.M)
        else:
            y=F.linear(self.context,self.M)
            if self.inc:
                assert y.size(1)==1
                if self.mstate is None:
                    self.mstate=y.float()
                    self.mn=1
                else:
                    self.mstate=self.mstate+y.float()
                    self.mn+=1
                s=self.mstate/math.sqrt(self.mn)
            else:
                if self.deploy:
                    self.mstate=y.float().sum(1,keepdim=True)
                    self.mn=y.size(1)
                s=y.cumsum(1)/torch.arange(1,y.size(1)+1,device=y.device,dtype=y.dtype).sqrt()[None,:,None]
        val=s.tanh()
        if k=='zero':val=val*0
        self.last_mod=val.detach()
        return val if self.shift is None else self.shift
    def forward(self,x,frozen=None):
        z=x if self.kind=='full'else x@self.A
        val=self.mod(x)
        if val is not None:
            z=z+val if self.kind_cond=='add'else z*(1+val)
        scores=self.scores(x)
        self.context=None
        if self.deploy:
            raw,idx=scores.topk(2,-1)
            gate=raw.softmax(-1)
            matrices=self.packed.index_select(0,idx.reshape(-1))
            x2=z.reshape(-1,1,z.size(-1)).expand(-1,2,-1).reshape(-1,z.size(-1),1)
            return (torch.bmm(matrices,x2).reshape(-1,2,WIDTH)*gate.reshape(-1,2,1)).sum(1).view_as(x)
        p=dense_gates(scores)
        if self.intervene is not None:p=self.intervene
        self.gates=p.detach()
        return delta(z,self.D,p)
def solver(arm,rates):
    lr,fast=rates
    source,modulation,r=FAMILIES[arm]
    def build(m,w,s,d,mode,rate):
        main=list(m.parameters())
        if arm=='dense':
            fastp=[m.layers[1].o.weight]
            main=[p for p in main if p is not fastp[0]]
        elif arm=='value':
            m.adapter=a=Expert('v',s['gate'],'full',train_gate=True)
            main.append(a.router)
            fastp=[a.D]
        else:
            m.adapter=a=ContextWrite(s,source,modulation,r)
            if arm in V_ARMS:a.which='v'
            if arm=='vFixed':a.router.requires_grad_(False)
            m.layers[1].n1.register_forward_hook(a.hook)
            main.append(a.router)
            fastp=[a.D]
            if r:fastp.append(a.A)
            if modulation!='none':fastp.append(a.M)
        opt=adam([dict(params=main,lr=lr),dict(params=fastp,lr=fast)],lr,w.device)
        assert len(main)+len(fastp)==len(list(m.parameters()))
        return opt
    return build
def prepare(b,w,block='o'):
    ss=setup(b,w,block)
    U,_,V=basis(getattr(b.layers[1],block).weight)
    ss['dirs']['S16']=(U[:,:16].contiguous(),V[:,:16].contiguous())
    return ss
def load_model(b,w,s,k,r,path):
    m=copy.deepcopy(b)
    opt=solver(k,r)(m,w,s,'S',k,r[0])
    x=torch.load(path,weights_only=True,map_location=w.device)
    m.load_state_dict(x['model'])
    opt.load_state_dict(x['opt'])
    assert x['seed']==w.seed and x['tokens']==x['step']*TOKEN
    return m,opt,x
@torch.no_grad()
def test_conditions(m,w):
    a=m.adapter
    info=diagnose(m,w)
    if not isinstance(a,ContextWrite)or a.kind_cond=='none':return info
    ref=evaluate(m,w)
    g=a.gates
    val=a.last_mod
    info['channel_sd']=float(val.reshape(-1,val.size(-1)).std(0).mean())
    info['saturated']=float((val.abs()>.98).float().mean())
    def rot(z):return z.reshape(12,16,4,TARGETS,z.size(-1)).roll(1,0).reshape_as(z)
    for tag,cur,jump in [('mod_only',rot(val),None),('both',rot(val),rot(g)),('no_mod',torch.zeros_like(val),None)]:
        a.shift=cur
        a.intervene=jump
        v=evaluate(m,w)
        info[tag]={k:v[k]for k in ['tail','old','macro_acc','unseen','general']}
    a.shift=None
    a.intervene=None
    return info
def smoke(p,idx,device):
    w=makeworld(13981+idx,device,'normal')
    b=warm(w,p/'base',True)
    s=prepare(b,w)
    v=prepare(b,w,'v')
    # Terminal model plus restored optimizer are tested on one additional, identical, unlogged counterfactual step.
    for k in (list(FAMILIES) if device=='cpu'else ['preMul','readGateMul','preAdd','vMul']):
        lr=GRID[1]
        fp=p/k
        st=v if k in V_ARMS else s
        trace=train_run(w,b,st,fp,'mod','S',k,lr[0],steps=4,trace_check=True,factory=solver(k,lr))
        check_events(fp,4,4*TOKEN)
        m,opt,x=load_model(b,w,st,k,lr,fp/'final.pt')
        def resume(m,opt):
            load_rng(x['rng'])
            ids=w.bank[w.stream[WARM+4]]
            opt.zero_grad(set_to_none=True)
            ce=objective(m(ids[:,:-1]),ids)
            ce.backward()
            opt.step()
            return ce.detach(),[z.detach().clone()for z in m.parameters()]
        actual,after=resume(m,opt)
        reloaded,op,xx=load_model(b,w,st,k,lr,fp/'final.pt')
        test,other=resume(reloaded,op)
        assert torch.equal(actual,test)and all(torch.equal(z,u)for z,u in zip(after,other))
        info=test_conditions(m,w)
        result=deployment(m,w)
        assert result['max_diff']<.001 and result['prefill_max']<.001 and result['prefix_diff']<.0001
        write_json(fp/'tests.json',dict(resumed=True,ce=float(test),cache=result,diag=info))
        print('smoke',k,round(float(test),5),result['max_diff'])
def choose(path):
    assert (path/'DONE').exists()
    rows={};scores={}
    for k in FAMILIES:
        opt=[]
        for r in GRID:
            v=[]
            for seed in range(14001,14005):
                y=read(path/f'seed{seed}'/label(k,r)/'result.json')
                assert y['tokens']==TOKEN*(MIX+REPLAY)
                h=y['hist'][-1]
                v.append(h['tail']+10*h['old'])
            scores[label(k,r)]=v
            opt.append((np.mean(v),r))
        rows[k]=min(opt)[1]
    return rows,scores
def execute(out,seed,choices=None,device='cuda'):
    w=makeworld(seed,device,'normal')
    p=out/f'seed{seed}'
    b=warm(w,p/'pre')
    write_json(p/'setting.json',annotate(w))
    score=evaluate(b,w)
    assert score['old_acc']>=.95
    s=prepare(b,w);v=prepare(b,w,'v')
    save_state(p/'bases.pt',dict(gate=s['gate'],dirs=s['dirs'],vdirs=v['dirs']))
    if choices is None:plans=[(k,r) for k in FAMILIES for r in GRID]
    else:
        plans=list(choices.items())
        for k in ('dense','read','value','preRank','preAdd','wordMul','readMul','prefix','preSham'):
            if (k,choices['preMul'])not in plans:plans.append((k,choices['preMul']))
    plans=[plans[j] for j in np.random.default_rng(2525+seed).permutation(len(plans))]
    write_json(p/'order.json',plans)
    for j,(k,r) in enumerate(plans):
        st=v if k in V_ARMS else s
        d='S16'if FAMILIES[k][2]==16 else 'S'
        f=p/label(k,r)
        x=train_run(w,b,st,f,'mod',d,label(k,r),r[0],trace_check=True,factory=solver(k,r))
        assert abs(x['init']['tail']-score['tail'])<1.e-6
        if j==0:check_events(f,MIX+REPLAY,x['tokens'])
        if choices:
            m,opt,y=load_model(b,w,st,k,r,f/'final.pt')
            assert abs(evaluate(m,w)['tail']-x['hist'][-1]['tail'])<1e-5
            obj=dict(primary=r==choices[k],key=k,rates=r,diagnostic=test_conditions(m,w))
            if obj['primary']:
                obj['deployment']=deployment(m,w,seed<=14104 and k in ('preMul','preRank','dense','read','value','preMul8','vMul','vRank'))
            write_json(f/'qual.json',obj)
            del m,opt,y
        print(seed,j+1,'of',len(plans),label(k,r),round(x['hist'][-1]['tail'],4),round(x['wall'],2))
    return len(plans)
def work(root,out,rank,stage):
    device='cuda'
    smoke(out/f'smoke{rank}',rank,device)
    if stage=='moddev':
        jobs=[14001+rank]
        choices=None
    else:
        jobs=[14101+rank+4*j for j in range(4)]
        choices,scores=choose(root/('moddev-'+os.environ.get('MDEV_VERSION',os.environ['ATTEMPT'])))
        write_json(out/f'choice{rank}.json',dict(rates=choices,grid=scores))
        print('selected',choices)
    sizes=[execute(out,j,choices) for j in jobs]
    return dict(jobs=jobs,arms=sizes,arm_tokens=(MIX+REPLAY)*TOKEN)
if __name__=='__main__':
    smoke(Path(os.environ['ROOT'])/os.environ['DRY_PATH'],0,'cpu')
