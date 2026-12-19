"""Compare preregistered budgets from unbranched deterministic trajectories."""
import json
import csv
import torch
import numpy as np
from scipy.special import log_expit,logsumexp

from panels import ROOT,sha,CODES
from aggregate import gather,paired
from evidence import OUT
from router_audit import official,bank,router,location,audit_files


def recalc(r):
    path=location(r,'confirm_budget','strong')
    file=ROOT/'budget_inputs'/f"{r['seed']}_{r['case']}_train.npz"
    train=dict(np.load(file))
    target=np.load(str(file).replace('_train.npz','_test.npz'))
    tally=np.bincount((train['j']*256+train['y']).ravel(),minlength=65536).reshape(256,256)
    assert np.diff(np.sort(tally,axis=1)[:,-2:],axis=1).min()>1
    base=tally.argmax(1)
    assert np.array_equal(base,target['base'])
    assert not np.intersect1d(train['j'][target['train_g']>0],target['hold']).size
    x=CODES[base[train['j'][:,0]]]
    y=CODES[train['y'][:,0]]
    c=(x==y).all(1).sum()
    bias=2*np.log((c+.5)/(len(x)-c+.5))
    saved=torch.load(path/'final.pt',map_location='cpu',weights_only=False)
    assert saved['tokens']==192*4096 and saved['input_sha256']==sha(file)
    assert saved['seed']==r['seed']+r['init']*100000 and np.isclose(saved['config']['bias'],bias)
    with np.load(path/'frames.npz') as ar:
        for step in (32,96,192):
            i=np.flatnonzero(ar['steps']==step).item()
            p={k:ar[k][i].astype(float) for k in saved['model']}
            if step==192:
                assert all(np.array_equal(p[k],v.numpy()) for k,v in saved['model'].items())
            gate=router(p,train['h'].astype(float),bias)
            z=np.concatenate([np.log(999)*x[None],2*x[None]+x@p['delta']])
            ll=log_expit(z*y[None]).sum(-1).T
            loss=-logsumexp(np.log(gate)+ll,axis=1).mean()
            assert abs(loss-r['train']['trace'][str(step)]['nll'])<1.e-5
            if step==32:
                continue
            choices=router(p,target['h'].astype(float),bias).argmax(1)
            outputs=bank(p,base)
            with np.load(path/f'eval{step}.npz') as ev:
                assert np.array_equal(ev['new'],choices) and np.array_equal(outputs,ev['pred'])
            hit=(outputs[choices[:,None],target['j']]==target['y'])
            a=r['results'][str(step)]['new']
            assert int((hit&(target['y']!=base[target['j']])).sum())==a['correct']
            assert np.isclose(hit[target['g']==0].mean(),a['normal'])
    target.close()


def analyze():
    data=official('confirm_budget')
    grouped=gather(data)
    out={}
    records=[]
    for case in ('rewire','same'):
        worlds=[w for (k,n),w in sorted(grouped.items()) if k==case]
        assert len(worlds)==16 and all(len(w)==4 for w in worlds)
        def pick_at(w,t):
            return min(w,key=lambda r:(r['train']['trace'][str(t)]['nll'],r['init']))
        results={}
        for label,step,selection in [('single96',96,0),('fixed192',192,-1),('single192',192,0),
                                      ('early32',96,32),('full',96,96)]:
            used=[w if selection==0 else [w[0] if selection==-1 else pick_at(w,selection)] for w in worlds]
            vals=[[r['results'][str(step)]['new'] for r in w] for w in used]
            metric=lambda name:[float(np.mean([r[name] for r in w])) for w in vals]
            scores=metric('tail')
            results[label]=dict(tail=np.mean(scores),worlds=scores,normal=np.mean(metric('normal')),
                         splits=sum(int(v>=.75) for v in metric('distinct')),worst=min(v['tail'] for w in vals for v in w),
                         over90=sum(int(v['tail']>=.9) for w in vals for v in w),
                         inits=[w[0]['init'] for w in used] if selection else None,
                         shuffle=np.mean([r['results'][str(step)]['shuffle']['tail'] for w in used for r in w]))
        for name,item in results.items():
            item['contrast']=paired(results['early32']['worlds'],item['worlds']).tolist()
            print(case,name,'mean',round(item['tail'],5),'normal',item['normal'],'split',item['splits'],
                  'low',round(item['worst'],3),'above90',item['over90'],'delta',np.round(item['contrast'],3))
        out[case]=results
        for w in worlds:
            for r in w:
                scores=r['train']['trace']
                rec=dict(case=case,seed=r['seed'],init=r['init'])
                for t in (32,96,192):
                    rec['train'+str(t)]=scores[str(t)]['nll']
                    if t>32:
                        for metric in ('tail','normal','correct','n','distinct'):
                            rec[metric+str(t)]=r['results'][str(t)]['new'][metric]
                    if t<192:
                        rec['selected'+str(t)]=int(r==pick_at(w,t))
                records.append(rec)
    for r in data:
        recalc(r)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'budget.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    (OUT/'budget.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print('Independently verified 128 starts, 384 scores, 256 evaluations.')


if __name__=='__main__':
    audit_files('confirm_budget')
    analyze()

