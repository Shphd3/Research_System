"""A13. Estimate the scope for moving probability mass to novel tokens with prefix information."""
import csv,json,sys,statistics,hashlib,shutil
from pathlib import Path
import numpy as np
from util import ROOT,save,sha,seal
from real_results import dump,verify


def fit(train,base,y,exp=1.,ridge=1.e-5,start=None):
    # Offset logistic likelihood. A class weight changes the gradient only in training.
    L=np.zeros(train.shape[1],dtype=np.float64) if start is None else start.copy()
    if exp!=1.:L[0]+=np.log(exp)
    assert train.shape[0]==base.size==y.size and np.all(train[:,0]==1.)
    reg=np.zeros_like(L)+len(y)*ridge;reg[0]=0.
    w=np.where(y,exp,1.)
    for _ in range(18):
        z=base+train@L
        p=1./(1.+np.exp(-z.clip(-100,100)))
        g=train.T@(w*(p-y))+reg*L
        H=train.T@((w*p*(1.-p))[:,None]*train)+np.diag(reg)
        if np.max(np.abs(g))<2.e-7*len(y):break
        step=np.linalg.solve(H,g)
        # Damped Newton updates, with train loss as the sole line search objective.
        F=np.dot(w,np.logaddexp(0.,z)-y*z)+.5*np.dot(L,reg*L)
        u=train@step
        for j in range(14):
            d=2.**(-j);v=z-d*u;r=L-d*step
            Q=np.dot(w,np.logaddexp(0.,v)-y*v)+.5*np.dot(r,reg*r)
            if Q<=F+1.e-8:break
        else:raise ArithmeticError('Newton direction failed')
        L=r
    assert np.max(np.abs(g))/len(y)<1.e-5
    return L


def logistic(v):
    x=v.clip(1.e-8,1.-1.e-8)
    return np.log(x)-np.log1p(-x)


def details(record,path,columns):
    arr=np.load(path/record['file'])
    D,T,K=arr.shape;assert D==4096 and T==256 and K==len(columns)
    cut=D*T//2
    r={k:np.ascontiguousarray(v,dtype='float64') for k,v in zip(columns,arr.reshape((-1,K)).T)}
    u=r['fresh'].astype(bool);rare=r['low'].astype(bool)
    mask=dict(all=u|~u,common=~rare,tail=rare,tail_new=rare&u,tail_seen=rare&~u,new=u,seen=~u,common_new=~rare&u)
    gate=r['vocab']
    fresh=r['posterior_fresh']
    allocated=r['rare_fresh']
    parts=dict(logit=logistic(fresh),old=logistic(r['base_fresh']),revised=logistic(r['corrected_fresh']),
               ptr=logistic(gate),entropy=r['entropy'],prior=r['base_entropy'],maximum=r['max_prob'],
               repeat_peak=r['repeat_max'],length=np.log1p(r['length']),n_types=np.log1p(r['distinct']),
               observed=r['last_observed'],mass_shift=r['base_fresh']-r['corrected_fresh'])
    denom=np.maximum(fresh,1.e-25)
    prop=allocated/denom
    cost=dict(actual=r['loss'],gate=-np.log(gate),readout=-np.log(r['corrected_fresh']),
              new=-np.log(denom),rare=-np.log(prop),pick=r['gold_choice'],total_alloc=-np.log(allocated))
    use=mask['tail_new']
    assert np.abs(cost['actual']-cost['new']-cost['rare']-cost['pick'])[use].max()<1.e-5
    bins=[]
    for sp,sl in [('devA',slice(None,cut)),('devB',slice(cut,None)),('both',slice(None))]:
        bins.append(dict(stage=record['stage'],arm=record['arm'],seed=record['seed'],split=sp,
                         n=int(use[sl].sum()),**{k:v[sl][use[sl]].mean() for k,v in cost.items()}))
    means={k:v[:cut].mean() for k,v in parts.items()}
    scales={k:v[:cut].std() for k,v in parts.items()}
    used=[k for k in parts if scales[k]>1.e-6]
    f=np.stack([np.ones_like(fresh)]+[(parts[k]-means[k])/scales[k] for k in used],-1)
    base=parts['logit']
    # Distribution identity. Conditional ranking within each set is invariant to the shift.
    outputs=[];weights={}
    for model in ['raw','intercept','context']:
        z=f[:,:1] if model=='intercept' else f
        initial=None
        for w in ([1] if model=='raw' else [1.,1.05,1.10,1.20]):
            if model=='raw':d=np.zeros(len(u)-cut)
            else:
                a=fit(z[:cut],base[:cut],u[:cut].astype(float),w,start=initial)
                if w==1.:initial=a
                d=z[cut:]@a
                weights[model+str(w)]=a.tolist()
            # Exact shift of all raw vocabulary and pointer probabilities after combining.
            shift=np.logaddexp(0.,base[cut:]+d)-np.logaddexp(0.,base[cut:])-u[cut:]*d
            obj=dict(stage=record['stage'],arm=record['arm'],seed=record['seed'],fit=model,weight=w,
                     offset_mean=float(d.mean()),offset_sd=float(d.std()))
            for name,m in mask.items():
                sel=m[cut:]
                obj[name+'_n']=int(sel.sum())
                obj[name+'_change']=float(shift[sel].mean())
                obj[name]=float((r['loss'][cut:]+shift)[sel].mean())
            obj['pass']=int(model!='raw' and obj['all_change']<=0 and obj['tail_new_change']<0 and
                            obj['tail_change']<0 and obj['tail_seen_change']<=.01)
            outputs.append(obj)
    return bins,outputs,dict(order=['intercept']+used,means=means,scales=scales,weights=weights)


def main(tag):
    path=ROOT/tag
    info=verify(path)
    records=json.load(open(path/'models.json'))
    out=ROOT/(tag+'_fit');out.mkdir()
    all_parts=[];results=[];fitted={}
    for r in records:
        p,v,c=details(r,path,info['columns'])
        all_parts+=p;results+=v;fitted[r['file']]=c
        print(r['file'],*[round(p[1][k],5) for k in ('actual','new','rare','pick')],sum(x['pass'] for x in v),flush=True)
    assert len({v['tail_new_n'] for v in results})==1
    dump(out/'parts.csv',all_parts);dump(out/'gate.csv',results);save(out/'fit.json',fitted)
    shutil.copy(__file__,out)
    seal(out,dict(capture=sha(path/'manifest.json'),plan='DEV A to B',per_half=2048*256))

if __name__=='__main__':main(sys.argv[1])

