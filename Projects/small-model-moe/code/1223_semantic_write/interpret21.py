"""Held-out diagnostics. Constant bias, calibrated log loss, and ranking."""
from statcommon import *
from scipy.special import expit
from scipy.optimize import minimize
from decompose21 import bdetail
def inputs(s,d,m):
    if d=='hold':
        p=J/f'format_{s}_{m}_action.npz'
        if not p.exists():return None
        z=np.load(p)
        return {k:margin(z,v) for k,v in [('root','ref'),('old','old'),('new','new')]}
    use=d=='fit' and m=='plain'
    p=J/f'slice_{s}_questions_plain_fit.npz' if use else J/f'deck_full_{s:06}_{d}_{m}_act.npz'
    if not p.exists():return None
    z=np.load(p)
    n=16 if d=='extra' else 32
    assert (z['g'].reshape(8,n,2,3,2)==np.arange(3)[None,None,None,:,None]).all()
    if use:return {k:margin(z,v) for k,v in [('root','ref'),('old','m0'),('new','m63')]}
    return {k:(z[k][:,0]-z[k][:,1]).reshape(8,n,2,3,2).mean(-1) for k in ['root','old','new','hold'] if k in z}
def fit(z,g):
    out=[]
    for node in range(1<<g):
        w=8>>g
        a=z[w*node:w*(node+1)].reshape(-1)
        y=np.repeat([1.,-1.],len(a)//2)
        center=np.mean(a*y)
        x=np.column_stack([a,y])
        def fun(theta):
            margin=x@theta
            obj=np.logaddexp(0,-margin).mean()+5e-5*theta@theta
            grad=-(x.T@expit(-margin))/len(y)+1.e-4*theta
            return obj,grad
        sol=minimize(fun,np.array([1.,0.]),jac=True,method='L-BFGS-B',bounds=[(1.e-4,None),(None,None)],options=dict(gtol=1.e-9,ftol=1.e-13))
        assert sol.success,sol
        out.append((center,*sol.x))
    return np.array(out)
def rank(x,g):
    # Scores are gold minus alternative; compare all left vs right items separately by style.
    n=x.shape[1];G=8>>g;w=bootw(8,n).reshape(-1,8,n)*(8*n)
    w=np.concatenate((np.ones((1,8,n)),w),axis=0)
    arr=[]
    for l in range(1<<g):
        sl=slice(l*G,(l+1)*G)
        a,b=np.split(x[sl].reshape(G*n,2),2)
        r=hit(a[:,None]+b[None,:]).mean(-1)
        p,q=np.split(w[:,sl].reshape(len(w),G*n),2,1)
        arr.append(((p@r)*q).sum(1)/(G*n/2)**2)
    return np.mean(arr,0)
def eval_one(x,g,par):
    z=np.repeat(par,8>>g,0)
    mu,a,b=[u[:,None,None] for u in z.T]
    label=signed(g)[:,None,None]
    adj=x-label*mu
    logit=a*x+b*label
    n=x.shape[1];w=bootw(8,n)
    w=np.concatenate([np.ones((1,n*8))/(n*8),w],axis=0)
    agg=lambda u:w@u.mean(-1).ravel()
    return dict(margin=agg(x),correct=agg(hit(x)),auc=rank(x,g),mean_correct=agg(hit(adj)),logit_correct=agg(hit(logit)),
            logscore=agg(-np.logaddexp(0,-x)),cal_logscore=agg(-np.logaddexp(0,-logit)))
def tables():
    rows=[];params=[];test=[];detail=[]
    for s in (3000,6000):
        for m in ('plain','fill','front'):
            tr=inputs(s,'fit',m)
            if tr is None:continue
            for g in range(3):
                pp={}
                for k,x in tr.items():
                    pp[k]=fit(x[...,g],g)
                    for node,(mu,a,b) in enumerate(pp[k]):
                        params.append(dict(step=s,mode=m,level=g+1,source=k,node=node,offset=mu,slope=a,intercept=b))
                for d in (['extra','hold'] if m!='front' else ['extra']):
                    te=inputs(s,d,m)
                    if te is None:continue
                    base=dict(step=s,mode=m,level=g+1,deck=d,n=8*te['root'].shape[1])
                    scores={k:eval_one(te[k][...,g],g,pp[k]) for k in pp}
                    if 'hold' in te:
                        scores['hold']=eval_one(te['hold'][...,g],g,pp['new'])
                    for k,v in scores.items():
                        rr=te[k][...,g]
                        for j in range(1<<g):
                            keep=(np.arange(8)//(8>>g)==j);classn=keep.sum()
                            y=rr[keep];ac=hit(y)
                            a,b=[stats(ac[...,q],classn) for q in (0,1)]
                            detail.append(dict(step=s,mode=m,level=g+1,deck=d,action=k,node=j,passed=min(a['l95'],b['l95'])>.5,
                                a_low=a['l95'],b_low=b['l95'],avg_m=y.mean(),**stats(ac.mean(-1),classn)))
                    for qty in scores['new']:
                        for what in ['old','root']+(['hold'] if 'hold' in scores else []):
                            m1=scores['new'][qty];m0=scores[what][qty]
                            rows.append(dict(**base,metric=qty,source=what,origin=scores['root'][qty][0],before=m0[0],after=m1[0],**bdetail(m1-m0)))
                            if m=='plain':test.append((base,what,qty,m1-m0))
                            else:
                                matches=[v for u,b,k,v in test if b==what and k==qty and u['step']==s and u['deck']==d and u['level']==g+1]
                                if matches:
                                    a=matches[0]
                                    rows.append(dict(**base,metric=qty,source='gap_'+what,origin='',before=m1[0]-m0[0],after=a[0],**bdetail(a-m1+m0)))
    for key,data in [('extra_effects',rows),('cal_params',params),('extra_nodes',detail)]:
        writecsv(key+'.csv',data)
    for r in rows:
        if r['level']==3 and r['metric'] in ['margin','correct','auc','mean_correct','cal_logscore'] and r['source'] in ['old','gap_old']:
            print(r['step'],r['mode'],r['deck'],r['metric'],r['source'],*(round(r[x],5) for x in ['mean','l95','h95']))
if __name__=='__main__':tables()
