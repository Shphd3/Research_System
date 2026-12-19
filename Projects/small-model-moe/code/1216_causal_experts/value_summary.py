"""A23: only actions chosen from the prefix are evaluated as proposals."""
import numpy as np
from util import ROOT,sha,shutil,seal
from real_results import verify,dump


def read(i):
    d=ROOT/f'a23_action_{i}'
    meta=verify(d)
    with np.load(d/'scores.npz') as z:
        records={k:z[k] for k in z.files}
    ix=records['labels'].tolist()
    assert records['index'].shape==(2048,256,len(ix)) and records['index'].max()<=8
    assert not records['index'][:,:,ix.index('abstain')].any()
    assert not records['coverage'][:,:,ix.index('abstain')].any()
    assert np.all(records['loss'][:,:,ix.index('oracle'),None]<=records['loss']+1.e-5)
    np.testing.assert_allclose(records['origin'][:,:,0],records['loss'][:,:,ix.index('abstain')])
    return meta,records


def report(name,meta,d):
    n=d['n']
    assert n.shape==(2048,5) and n[:,0].sum()==524288 and n[:,1].sum()==84208
    ids=d['labels'].tolist()
    col={h:[ids.index(k) for k in pack] for h,pack in meta['groups'].items()}
    # Average actual outcomes across dictionaries, never rerank their actions using labels.
    col.update({k:[ids.index(k)] for k in ids if k not in col})
    panels=list(col)
    den=n.sum(0)
    values={key:np.stack([d[key][:,:,v].mean(2) for v in col.values()],axis=2)
            for key in ['loss','coverage','positive','best']}
    means={k:v.sum(0)/den[:,None] for k,v in values.items()}
    rng=np.random.default_rng(231217)
    matrix=values['loss'].reshape(2048,-1)
    draws=[]
    for _ in range(20):
        a=rng.multinomial(2048,np.ones(2048)/2048,size=100)
        draws.append((a@matrix).reshape(100,5,-1)/(a@n)[:,:,None])
    loss=np.concatenate([means['loss'][None],*draws])
    reports=[];comparisons=[]
    for j,metric in enumerate(meta['metrics']):
        for k,p in enumerate(panels):
            info=dict(model=name,group=metric,method=p,n=int(den[j]))
            reports.append(dict(**info,**{m:v[j,k] for m,v in means.items()}))
            competitors=['abstain']
            if p=='mse':competitors+=['h','q','random','constant','argmax','score','roll']
            if p in ['h_mse','q_mse']:
                competitors+=[p[0],p[0]+'_random','mse']
            for ctrl in competitors:
                if ctrl==p:continue
                gap=loss[:,j,k]-loss[:,j,panels.index(ctrl)]
                lo,hi=np.quantile(gap[1:],[.025,.975])
                comparisons.append(dict(**info,control=ctrl,delta=gap[0],lo=lo,hi=hi,win=int(hi<0)))
    return reports,comparisons


def main():
    rows=[];compare=[];gate=[];inputs={}
    for i,name in enumerate(['f10.3','f5b.4']):
        a,b=report(name,*read(i))
        chosen=[r for r in b if r['method']=='mse' and r['group'] in ('all','new') and
                       r['control'] in ('abstain','h','q','random','constant','argmax')]
        assert len(chosen)==12
        gate.append(dict(model=name,required=len(chosen),passed=sum(r['win'] for r in chosen)))
        rows+=a;compare+=b
        inputs[name]=sha(ROOT/f'a23_action_{i}/manifest.json')
    dst=ROOT/'a23_summary'
    dst.mkdir()
    shutil.copy(__file__,dst)
    dump(dst/'results.csv',rows)
    dump(dst/'comparisons.csv',compare)
    dump(dst/'criteria.csv',gate)
    seal(dst,dict(inputs=inputs,draws=2000,seed=231217,unit='documents'))


if __name__=='__main__':main()
