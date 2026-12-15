"""Fit an inference scalar on past NTP tokens, no task labels. Deployment cost is unchanged."""
import numpy as np,torch,time,multiprocessing as mp
from fold_syn import cases,ROOT,make,load,read
from world import *
from fold import norm,apply_selected,table
from synthetic import objective,evaluate
from torch.nn import functional as F
from torch import nn
import pandas as pd,sys
GRID=[0.,.5,.75,1.,1.125,1.25,1.5,2.]
def choose(curve):return min(range(len(GRID)),key=lambda j:(curve[j],abs(GRID[j]-1),j))
class Scaled(nn.Module):
    def __init__(self,W,D,gate,k,r=1.):
        super().__init__()
        self.register_buffer('shared',W.detach())
        self.register_buffer('D',(r*D).detach())
        self.register_buffer('route',gate.detach())
        self.k=k
    @torch.no_grad()
    def forward(self,x):
        s=F.linear(norm(x),self.route)
        if self.k==1:p=F.one_hot(s.argmax(-1),self.route.size(0)).to(x)
        else:
            vals,ind=s.topk(2,-1)
            p=torch.zeros_like(s).scatter(-1,ind,vals.softmax(-1))
        self.use=p.argmax(-1)
        return F.linear(x,self.shared)+apply_selected(x,p,self.D,torch.ones_like(p[...,0],dtype=torch.bool))
@torch.no_grad()
def one(case):
    tag,seed,style,path,name,b,arm=case
    w=make(seed,style)
    m=load(path/name,b)
    check=read(path/name/'result.json')['hist'][-1]
    W=getattr(m.layers[1],b).weight
    D=m.adapter.D
    R=m.adapter.router
    m.adapter=None
    base=dict(family=tag,seed=seed,style=style,arm=arm)
    rows=[];lines=[]
    def setm(k,r):setattr(m.layers[1],b,Scaled(W,D,R,k,r))
    for start,phase in [(WARM,'history'),(WARM+MIX,'replay')]:
        ids=w.bank[w.stream[start:start+8].flatten()]
        assert len(ids)==512
        for k in (1,2):
            ce=[];tc=[]
            tic=time.monotonic()
            for j,r in enumerate(GRID):
                setm(k,r)
                z=m(ids[:,:-1])
                ce.append(float(objective(z.double(),ids)))
                if r==1:tc=[float(objective(z.double()*s,ids))for s in GRID]
            seconds=time.monotonic()-tic
            for key,sel in [('branch',ce),('temperature',tc)]:
                if key=='temperature'and phase=='replay':continue
                index=choose(sel)
                for i,v in enumerate(sel):
                    lines.append({**base,'phase':phase,'k':k,'target':key,'multiplier':GRID[i],'score':v,'selected':index==i})
                for i in ([GRID.index(1.),index]if phase=='history' and key=='branch'else[index]):
                    r=GRID[i]
                    setm(k,r if key=='branch'else 1.)
                    h=m.head.register_forward_hook(lambda l,inp,out:out*r)if key=='temperature'else None
                    try:vals=evaluate(m,w)
                    finally:
                        if h is not None:h.remove()
                    if key=='branch'and r==1 and k==2:assert abs(vals['tail']-check['tail'])<.001
                    label=phase if key=='branch'else'temperature'
                    if key=='branch' and phase=='history'and i==GRID.index(1.)and not any(t['tune']=='fixed'and t['k']==k for t in rows):label='fixed'
                    rows.append({**base,'tune':label,'k':k,'factor':r,'cost':k/2 if r>0 or key=='temperature' else 0.,
                             'cal_tokens':len(ids)*14,'seconds':seconds,'cal_ce':sel[i],**vals})
    assert len(rows)==8
    return rows,lines
if __name__=='__main__':
    torch.set_num_threads(1)
    tag=sys.argv[1]
    plans=list(cases(tag));runs=[];lines=[]
    assert len(plans)==(72 if tag=='s5'else 32)
    with mp.get_context('fork').Pool(6)as pool:
        for j,(rec,curve)in enumerate(pool.imap_unordered(one,plans)):
            runs+=rec;lines+=curve
            if j%8==7:print('finished',j+1,flush=True)
    for name,records in [('raw',runs),('grid',lines)]:
        df=pd.DataFrame(records).sort_values(['seed','style','arm','k'])
        df.to_csv(ROOT/'reviews'/('gain_'+tag+'_'+name+'.csv'),index=False,encoding='utf-8-sig')
    print(len(runs),len(lines))
