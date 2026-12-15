"""S10. Do we need a separately calibrated conditional branch? Same 8-point grid as S8."""
import torch
from torch.nn import functional as F
import numpy as np,sys,pandas as pd,multiprocessing as mp
from world import *
from fold_syn import ROOT,read,make,load
from rehearse import pairs
from calibrate import Scaled,GRID,choose
from tiny import LM,objective
from synthetic import evaluate
from fold import fit_shared
class Linear(torch.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.w=w
    def forward(self,x):return F.linear(x,self.w)
@torch.no_grad()
def run(job):
    tag,seed,style,path,name,b,arm=job
    w=make(seed,style)
    ids=w.bank[w.stream[WARM:WARM+8].flatten()]
    obs=torch.bincount(w.stream[WARM:WARM+8].flatten()//4,minlength=192)
    outside=obs[w.rare_t]==0
    assert int(outside.sum())>0
    if arm=='dense':
        m=LM()
        m.load_state_dict(torch.load(path/name/'final.pt',map_location='cpu',weights_only=True)['model'])
        prior=torch.load(path/'pre'/'warm.pt',map_location='cpu',weights_only=True)['model']
        targets=['matrix','from_warm']
    else:
        m=load(path/name,b)
        tr={};m(ids[:,:-1],trace=tr)
        R=m.adapter.router
        D=m.adapter.D
        C=fit_shared(tr[b],D,R)[0]
        m.adapter=None
        targets=['matrix','whole','merged','contrast','common','only_experts']
    checkpoint=read(path/name/'result.json')['hist'][-1]
    rows=[];curves=[]
    for where in ['v','o']if arm=='dense'else[b]:
        layer=m.layers[1]
        original=getattr(layer,where)
        W=original.weight
        if arm=='dense':W0=prior['layers.1.'+where+'.weight']
        def fn(mode,r):
            if arm=='dense':
                if mode=='matrix':return Linear(W*r)
                return Linear(W0+r*(W-W0))
            if mode=='merged':return Linear(W+r*C)
            if mode=='matrix':return Scaled(W*r,D,R,2)
            if mode=='whole':return Scaled(W*r,D,R,2,r)
            if mode=='contrast':return Scaled(W+C,D-C,R,2,r)
            if mode=='common':return Scaled(W+r*C,D-C,R,2)
            if mode=='only_experts':return Scaled(W,D,R,2,r)
            raise ValueError(mode)
        for mode in targets:
            meta=dict(tag=tag,seed=seed,arm=arm,block=where,scale_target=mode)
            losses=[]
            for r in GRID:
                setattr(layer,where,fn(mode,r))
                out=m(ids[:,:-1])
                losses.append(float(objective(out.double(),ids)))
                if r==1. and mode!='merged':
                    assert abs(evaluate(m,w)['tail']-checkpoint['tail'])<.001
            pick=choose(losses)
            curves.extend([{**meta,'r':r,'ce':val,'selected':j==pick}for j,(r,val)in enumerate(zip(GRID,losses))])
            fac=GRID[pick]
            setattr(layer,where,fn(mode,fac))
            q=evaluate(m,w)
            logits=m(w.bank[:,:-1])[:,ANSWER]
            y=w.bank[:,ANSWER+1]
            per=F.cross_entropy(logits,y,reduction='none').view(192,4)[w.rare_t]
            hit=logits.argmax(-1).eq(y).float().view(192,4)[w.rare_t]
            rows.append({**meta,'factor':fac,'cal_ce':losses[pick],'n_absent':int(outside.sum()),
                     'fresh_nll':float(per[outside,3].mean()),'fresh_hit':float(hit[outside,3].mean()),**q})
        setattr(layer,where,original)
    return rows,curves
if __name__=='__main__':
    tag=sys.argv[1];torch.set_num_threads(1)
    plans=list(pairs(tag))
    assert len(plans)==48
    runs=[];curves=[]
    with mp.get_context('fork').Pool(6)as pool:
        for j,(a,b) in enumerate(pool.imap_unordered(run,plans)):
            runs+=a;curves+=b
            if j%8==7:print('count',j+1,flush=True)
    assert len(runs)==256
    for what,rec in [('raw',runs),('grid',curves)]:
        x=pd.DataFrame(rec).sort_values(['seed','block','arm','scale_target'])
        x.to_csv(ROOT/'reviews'/('where_'+tag+'_'+what+'.csv'),index=False,encoding='utf-8-sig')
    print(len(runs),len(curves))
