"""Stage E4 follow-up. Shapley completeness, within-label ranking, calibration."""
from statcommon import *
import math
def fname(s,d='questions',mode='plain',split='hold'):
    return J/f'slice_{s}_{d}_{mode}_{split}.npz'
def decode(s,d='questions',mode='plain',split='hold'):
    z=np.load(fname(s,d,mode,split))
    assert float(z['check'])<1.e-4
    if d=='questions':
        return {k:margin(z,k) for k in z if z[k].ndim==2}
    return {k:(z[k][:,0]-z[k][:,1]).reshape(2,2,64,2).mean(-1) for k in z if z[k].ndim==2}
def svalues(mat,n):
    # matrix [2^n,...], probability of prefix set of size k is 1/(n*choose(n-1,k))
    assert len(mat)==2**n
    weights=np.zeros((n,2**n))
    for bit in range(n):
        for c in range(len(mat)):
            if c>>bit&1:continue
            w=1/(n*math.comb(n-1,c.bit_count()))
            weights[bit,c]=-w;weights[bit,c|1<<bit]=w
    vals=np.tensordot(weights,mat,axes=(1,0))
    assert np.max(abs(vals.sum(0)-(mat[-1]-mat[0])))<1e-10
    return vals
def auc_boot(m,g,node=None):
    # m [8,32,styles]. Node balanced. Bootstrap complete families within leaves.
    w=bootw(8,32).reshape(-1,8,32)*32*8
    w=np.concatenate([np.ones((1,8,32)),w],0)
    k=8>>g; nn=k*16
    use=range(1<<g) if node is None else [node]
    vals=np.zeros(len(w))
    for j in use:
        sl=slice(j*k,(j+1)*k)
        a,b=np.split(m[sl].reshape(k*32,-1),2)
        pairs=hit(a[:,None,:]+b[None,:,:]).mean(-1)
        wl,wr=np.split(w[:,sl].reshape(len(w),-1),2,axis=1)
        vals+=((wl@pairs)*wr).sum(1)/nn**2/len(use)
    return vals
def bdetail(x):
    a,b,c,d=np.quantile(x[1:],[.025,.975,.025/3,1-.025/3])
    return dict(mean=x[0],l95=a,h95=b,lo_sim=c,hi_sim=d)
def tables(v,tag,choices,acc,ranking,fit=None):
    for g in range(3):
        cache={}
        for node in [-1,*range(1<<g)]:
            members=np.ones(8,dtype=bool) if node==-1 else np.arange(8)//(8>>g)==node
            nn=int(members.sum())
            cache={k:auc_boot(v[k][...,g],g,None if node==-1 else node) for k in ['ref','m0','m63','m3','m60']}
            for metric,i,j in [('update','m0','m63'),('stem_on4','m0','m3'),('stem_on5','m60','m63'),('outside_on4','m0','m60'),('outside_on5','m3','m63'),('4to6','m0','ref'),('5to6','m63','ref')]:
                a,b=(v[r][members,...,g] for r in [i,j])
                base=dict(**tag,level=g+1,node=node,which=metric)
                ranking.append(dict(**base,n=nn*32,before=cache[i][0],after=cache[j][0],**bdetail(cache[j]-cache[i])))
                for typ,y,z in [('margin',a,b),('correct',hit(a),hit(b)),('logloss_gain',-np.logaddexp(0,-a),-np.logaddexp(0,-b))]:
                    delta=z-y
                    acc.append(dict(**base,quantity=typ,before=y.mean(),after=z.mean(),improve=int((delta>0).sum()),worsen=int((delta<0).sum()),**stats(delta.mean(-1),nn)))
                if fit is not None:
                    aa=a-fit_offset(fit[i][...,g],g)[members]
                    bb=b-fit_offset(fit[j][...,g],g)[members]
                    delta=hit(bb)-hit(aa)
                    acc.append(dict(**base,quantity='calibrated',before=hit(aa).mean(),after=hit(bb).mean(),improve=int((delta>0).sum()),worsen=int((delta<0).sum()),**stats(delta.mean(-1),nn)))
            if node==-1:
                for k in ['ref','m0','m3','m60','m63']:
                    u=v[k][...,g]
                    choices.append(dict(**tag,level=g+1,code=k,margin=u.mean(),acc=hit(u).mean(),auc=cache[k][0],correct=hit(u).sum(),families=256))
def main():
    scores=[];rank=[];choices=[];effects=[];ca=[];real=[]
    for s in [3000,6000]:
        if fname(s,'real').exists():
            v=decode(s,'real')
            for x,y in [('m0','m63'),('m0','m3'),('m60','m63'),('m0','m60'),('m3','m63'),('m0','ref'),('m63','ref')]:
                for typ,vals in [('margin',v),('correct',{k:hit(r) for k,r in v.items()})]:
                    real.append(dict(step=s,typ=typ,source=x,target=y,before=vals[x].mean(),after=vals[y].mean(),**stats(vals[y]-vals[x],4)))
        for mode in ['plain','nocue','code','shuffle']:
            if not fname(s,mode=mode).exists():continue
            tag=dict(step=s,mode=mode)
            v=decode(s,mode=mode)
            fit=decode(s,mode=mode,split='fit') if fname(s,mode=mode,split='fit').exists() else None
            tables(v,tag,choices,scores,rank,fit)
            if mode!='plain':continue
            vals=np.stack([v['m'+str(k)] for k in range(64)])
            for qty,z in [('margin',vals),('correct',hit(vals)),('logloss_gain',-np.logaddexp(0,-vals))]:
                shap=svalues(z,6)
                sep=svalues(z[[0,3,60,63]],2)
                for key,val in list(zip(['stem_K','stem_F','prompt_K','prompt_F','answer_K','answer_F'],shap))+[
                    ('stem',shap[:2].sum(0)),('prompt',shap[2:4].sum(0)),('answer',shap[4:].sum(0)),('outside',shap[2:].sum(0)),
                    ('total',shap.sum(0)),('K',shap[::2].sum(0)),('F',shap[1::2].sum(0)),
                    ('two_stem',sep[0]),('two_outside',sep[1]),('interaction',z[63]-z[60]-z[3]+z[0])]:
                    for node in [-1,0,1,2,3]:
                        a=val if node==-1 else val[2*node:2*node+2]
                        for gg in [0,1,2,3]:
                            u=a[...,gg] if gg<3 else a[...,2]-a[...,0]
                            effects.append(dict(**tag,quantity=qty,component=key,level=gg+1,node=node,**stats(u.mean(-1),len(a)),styleA=u[...,0].mean(),styleB=u[...,1].mean()))
            for code in range(64):
                for g in [0,1,2]:
                    a=vals[code,...,g]
                    ca.append(dict(**tag,mask=code,level=g+1,margin=a.mean(),correct=hit(a).sum(),**stats(hit(a).mean(-1))))
    for name,x in [('split_scores',scores),('split_rank',rank),('split_grid',choices),('split_effects',effects),('split_all',ca),('split_real',real)]:
        if x:writecsv(name+'.csv',x)
    for r in effects:
        if r['node']==-1 and r['level'] in [1,3] and r['component'] in ['stem','prompt','answer','total','K','F'] and r['quantity'] in ['correct','margin']:
            print(r['step'],r['quantity'],r['component'],r['level'],*(round(r[x],5) for x in ['mean','l95','h95']))
    for r in rank:
        if r['node']==-1 and r['which']=='update' and r['level'] in [1,3]:
            print('AUC',r['step'],r['mode'],r['level'],*(round(r[x],5) for x in ['before','after','mean','l95','h95']))
if __name__=='__main__':main()
