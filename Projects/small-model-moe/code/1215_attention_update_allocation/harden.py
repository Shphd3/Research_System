"""S7. Distinguish winner direction, residual scale, and numerical changes at a score cutoff."""
import math,time,sys,os
from pathlib import Path
import torch,numpy as np,pandas as pd
from torch.nn import functional as F
from fold import Switch,norm,table,original,apply_selected
from fold_syn import ROOT,load,make,read,cases,gateset
from synthetic import evaluate
from world import *
from telemetry import write_json
HARD=['full','top1','scaled2','scaled1','beta2','beta4','fit50','gap50']
@torch.no_grad()
def gains(x,par):
    W,D,router,C,mean,coef,cuts=par
    p=table(x,router)
    t=F.one_hot(p.argmax(-1),4).to(p.dtype)
    u=original(x,p,D)
    v=original(x,t,D)
    scale=(v.double().square().sum()/u.double().square().sum().clamp_min(1.e-30)).sqrt()
    vf=F.linear(norm(x),coef[:1]).reshape(-1).sort().values
    l,h=int(.49*len(vf)),int(.51*len(vf))
    j=l+int((vf[l+1:h+1]-vf[l:h]).argmax())
    cut=(vf[j]+vf[j+1])*.5
    return dict(scale=float(scale),cut=float(cut),interval=float(vf[j+1]-vf[j]),rms=float(u.square().mean().sqrt()))
class Harden(Switch):
    def __init__(self,par,stats,mode):
        W,D,r,C,avg,coef,cuts=par
        if mode=='gap50':
            cuts=cuts.clone()
            cuts[0,0]=stats['cut']
        if mode in ('scaled1','scaled2'):D=D*(1./stats['scale']if mode=='scaled1'else stats['scale'])
        if mode.startswith('beta'):r=r*int(mode[-1])
        key=('fit50' if mode.startswith(('fit','gap'))else ('top1' if mode in ('scaled1','top1') else 'full'))
        super().__init__(W,D,r,C,avg,coef,cuts,key)
    @torch.no_grad()
    def forward(self,x):
        if self.mode=='top1':
            # Top-1 softmax over the selected set normalizes to 1.
            choice=F.linear(norm(x),self.router).argmax(-1)
            self.record=choice
            p=F.one_hot(choice,4).to(x)
            return F.linear(x,self.base)+apply_selected(x,p,self.experts,torch.ones_like(choice,dtype=torch.bool))
        return super().forward(x)
@torch.no_grad()
def verify_cache(w,m,ja):
    ids=w.bank[::12,:-1]
    ref=m(ids)
    orig=ja.record.clone()
    out=[];use=[];kv=None
    for j in range(TARGETS):
        y,kv=m(ids[:,j:j+1],past=kv,cache=True)
        out.append(y)
        use.append(ja.record)
    cur=torch.cat(out,1);bits=torch.cat(use,1)
    return dict(cached=float((cur-ref).abs().amax()),flips=int(cur.argmax(-1).ne(ref.argmax(-1)).sum()),
        binary_changed=int((bits!=orig).sum()),npos=ids.numel(),slots=','.join(map(str,torch.where(bits!=orig)[1].tolist())))
def one(plan):
    tag,seed,style,path,name,b,arm=plan
    w=make(seed,style)
    m=load(path/name,b)
    tr={}
    with torch.no_grad():m(w.bank[w.stream[WARM:WARM+8].flatten(),:-1],trace=tr)
    params,stats=gateset(w,m,b)
    aux=gains(tr[b],params)
    out=[]
    for k in HARD:
        ja=Harden(params,aux,k)
        setattr(m.layers[1],b,ja)
        met=evaluate(m,w)
        assert np.isfinite(list(met.values())).all()
        if k=='full':assert abs(met['tail']-read(path/name/'result.json')['hist'][-1]['tail'])<.001
        call=float(ja.record.float().mean())if k in ('fit50','gap50')else (.5 if k in ('top1','scaled1')else 1.)
        checks=verify_cache(w,m,ja) if k in ('full','fit50','gap50','top1')else {}
        out.append(dict(family=tag,seed=seed,style=style,arm=arm,mode=k,case=name,cost=call,**aux,**met,**checks))
    return out
if __name__=='__main__':
    import multiprocessing as mp
    torch.set_num_threads(1)
    tag=sys.argv[1]
    plans=list(cases(tag));data=[]
    assert len(plans)==(72 if tag=='s5'else 32)
    with mp.get_context('fork').Pool(5)as pool:
        for rows in pool.imap_unordered(one,plans):data+=rows
    df=pd.DataFrame(data).sort_values(['seed','arm','style','mode'])
    name=ROOT/'reviews'/('hard_'+tag+'_raw.csv')
    df.to_csv(name,index=False,encoding='utf-8-sig')
    print('saved',name,len(data))
