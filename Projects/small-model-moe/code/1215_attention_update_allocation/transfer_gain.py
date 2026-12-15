"""S11 post hoc. Frozen calibration vs no on-device calibration, learned vs fixed V. No training."""
from calibrate import Scaled,choose,GRID
from fold_syn import ROOT,load,make,read,digest
from world import WARM,ANSWER,TARGETS
from read_s2 import boot
from synthetic import evaluate,objective
import pandas as pd, numpy as np, torch, multiprocessing as mp
from torch.nn import functional as F
BASE=ROOT/'reviews'
class Layer(Scaled):
    @property
    def record(self):return self.use
def export(name,d):
    x=pd.DataFrame(d)
    x.to_csv(BASE/('external_'+name+'.csv'),index=False,encoding='utf-8-sig')
    return x
def fit():
    raw=pd.read_csv(BASE/'gain_s2_grid.csv')
    g=raw[(raw.arm=='value')&(raw.phase=='history')&(raw.target=='branch')]
    assert len(g)==16*2*len(GRID)
    vals=g.groupby(['k','multiplier'],as_index=False).score.mean()
    regs={k:GRID[choose(vals[vals.k==k].set_index('multiplier').score.loc[GRID].to_numpy())]for k in (1,2)}
    vals['pick']=[regs[row.k]==row.multiplier for _,row in vals.iterrows()]
    export('pick',vals)
    return regs
@torch.no_grad()
def check(m,x):
    full=m(x)
    ref=m.layers[1].v.record
    old=None;st=[];a=[]
    for t in range(x.size(1)):
        y,old=m(x[:,t:t+1],past=old,cache=True)
        st.append(y);a.append(m.layers[1].v.record)
    merged=torch.cat(st,1)
    return dict(targets=x.numel(),maxlogit=float((full-merged).abs().max()),switches=int((ref!=torch.cat(a,1)).sum()),flips=int((full.argmax(-1)!=merged.argmax(-1)).sum()))
@torch.no_grad()
def one(job):
    dev,seed,arm,rate,fixed=job
    p=ROOT/('moddev-r6'if dev else'modtest-r6')/f'seed{seed}'
    d=p/f'{arm}_0.001_{rate:g}'
    w=make(seed,'normal')
    assert read(p/'setting.json')['bank']==digest(w.text)
    m=load(d,'v')
    layer=m.layers[1];W=layer.v.weight
    D=m.adapter.D;R=m.adapter.router
    orig=m(w.bank[:,:-1])
    m.adapter=None
    cal=w.stream[WARM:WARM+8].flatten()
    ids=w.bank[cal]
    absent=torch.bincount(cal//4,minlength=192)[w.rare_t]==0
    rows=[]
    for k in (1,2):
        scores=[]
        for r in GRID:
            layer.v=Layer(W,D,R,k,r)
            scores.append(float(objective(m(ids[:,:-1]).double(),ids)))
        for mode,r in [('default',1.),('shared',fixed[k]),('local',GRID[choose(scores)])]:
            layer.v=Layer(W,D,R,k,r)
            raw=m(w.bank[:,:-1])
            if k==2 and r==1.:
                assert (raw-orig).abs().max()<1.e-4
            res=evaluate(m,w)
            if k==2 and r==1.:
                assert abs(res['tail']-read(d/'result.json')['hist'][-1]['tail'])<.001
            y=w.bank[:,ANSWER+1];out=raw[:,ANSWER]
            hit=out.argmax(-1).eq(y).float().view(192,4)[w.rare_t]
            ce=F.cross_entropy(out,y,reduction='none').view(192,4)[w.rare_t]
            pos=check(m,w.bank[::12,:-1])
            rows.append(dict(stage='dev'if dev else'confirm',seed=seed,arm=arm,rate=rate,k=k,mode=mode,
                gain=r,fresh=int(absent.sum()),new_acc=float(hit[absent,3].mean()),new_nll=float(ce[absent,3].mean()),
                **pos,**res))
    return rows
def main():
    torch.set_num_threads(1)
    fixed=fit()
    plans=[(False,seed,arm,r,fixed) for seed in range(14101,14117) for arm,r in [('value',.001),('vFixed',.004)]]
    plans.extend([(True,seed,a,r,fixed)for seed in range(14001,14005)for r in (.001,.004)for a in ('value','vFixed')])
    print('external choice',fixed,flush=True)
    with mp.get_context('fork').Pool(5)as pool:
        rows=[]
        for j,a in enumerate(pool.imap_unordered(one,plans)):
            rows+=a
            if j%8==7:print('verified',j+1,flush=True)
    assert len(rows)==48*6
    x=export('runs',pd.DataFrame(rows).sort_values(['stage','seed','arm','rate','k','mode']))
    u=export('means',x.groupby(['stage','arm','rate','k','mode'],as_index=False).mean(numeric_only=True))
    p=x[x.stage=='confirm']
    raw=pd.read_csv(BASE/'gain_s3_raw.csv').query("arm=='value' and tune=='history'")
    join=p[(p.arm=='value')&(p['mode']=='local')].merge(raw,on=['seed','k'])
    assert len(join)==32 and np.allclose(join.tail_x,join.tail_y)
    tests=[]
    for k in [1,2]:
        v=p[p.k==k]
        for metric in ['tail','macro_acc','new_nll','new_acc','general','old']:
            table=v.pivot(index='seed',columns=['arm','mode'],values=metric)
            for left,right in [(('value',q),('vFixed',q))for q in ('default','shared','local')]+[((a,q),(a,'local')) for q in ['shared','default']for a in ['value','vFixed']]:
                tests.append(dict(k=k,metric=metric,left='-'.join(left),right='-'.join(right),**boot(table[left]-table[right])))
    export('paired',tests)
    print('cache',x.maxlogit.max(),x.flips.sum(),x.switches.sum(),x.targets.sum())
    print(u[u.stage=='confirm'][['arm','k','mode','gain','tail','macro_acc','old','general','new_acc']].round(5).to_string(index=False))
if __name__=='__main__':main()
