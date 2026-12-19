"""Can a prefix alone identify when to strengthen the top read slot? Frozen A23 actions."""
import sys
import numpy as np
from util import ROOT,sha,shutil,seal
from real_results import verify,dump

COLS=['all','new','seen','common','tail']
KINDS=['joint','raw','id','h','q','rank']


def make(h,q):
    # A24: no NLL, reward, next token or group is an input.
    p=q.astype(np.float64).reshape(-1,8)
    a=h.astype(np.float64).reshape(-1,256)
    loc=np.eye(8)[p.argmax(1)]
    rank=np.sort(p,axis=1)[:,::-1]
    strength=np.column_stack((rank,-np.sum(p*np.log(p.clip(1.e-24)),1),
                         rank[:,0]-rank[:,1],np.sum(p*p,1)))
    full=np.column_stack((p,strength,loc,loc*rank[:,:1]))
    together=np.column_stack((a,full))
    return dict(joint=together,raw=together,id=full,h=a,q=p,rank=strength)


def sample(path,i):
    with np.load(path/f'part{i:04d}.npz') as z:
        assert int(z['start'])==i
        q=z['q']
        x=make(z['h'],q)
        gain=np.take_along_axis(z['value'],q.argmax(-1)[...,None],2)[...,0].reshape(-1).astype('float64')
        loss=z['nll'].reshape(-1).astype('float64')
        tail=z['tail']
        new=z['fresh']
        groups=np.stack([np.ones_like(tail),tail&new,tail&~new,~tail,tail],2)
    return x,gain,loss,groups


def fit(path):
    if not (path/'manifest.json').exists():raise FileNotFoundError(path)
    gram={}
    for i in range(0,2048,32):
        x,g,l,_=sample(path,i)
        risk=g*(1.+.1*(2*l-g)/8.)
        for k,r in x.items():
            a=np.column_stack((r,np.ones(len(r)),g if k=='raw' else risk))
            gram[k]=gram.get(k,0)+a.T@a
    out={}
    for k,z in gram.items():
        assert z[-2,-2]==524288
        b=z/z[-2,-2]
        mu=b[-2,:-2]
        cov=b[:-2,:-2]-np.outer(mu,mu)
        coef=b[:-2,-1]-mu*b[-2,-1]
        v=np.linalg.solve(cov+.01*np.diag(np.diag(cov).clip(1.e-8)),coef)
        out[k]=np.append(v,b[-2,-1]-mu@v)
    return out


def score(path,coefs):
    rows=[];occ=[];totals=[]
    for i in range(2048,4096,32):
        x,g,l,m=sample(path,i)
        masks=m.reshape(-1,len(COLS))
        actions=dict(keep=np.zeros(len(l)),always=np.ones(len(l)))
        for k,c in coefs.items():
            cut=x[k]@c[:-1]+c[-1]>0.
            other=np.roll(cut.reshape(32,256),1,axis=0).reshape(-1)
            assert cut.sum()==other.sum()
            actions[k]=cut
            actions[k+'_donor']=other
        a=np.stack(list(actions.values()),1)
        # loss and count by document
        rows.append(np.einsum('btk,btm->bkm',(l[:,None]-g[:,None]*a).reshape(32,256,-1),m))
        occ.append(np.einsum('btk,btm->bkm',a.reshape(32,256,-1),m))
        totals.append(m.sum(1))
    return dict(names=np.array(list(actions)),loss=np.concatenate(rows),active=np.concatenate(occ),
                n=np.concatenate(totals))


def measures(name,res):
    ids=list(res['names'])
    best=res['loss'].reshape(64,32,-1).sum(1)
    n=res['n'].reshape(64,32,-1).sum(1)
    rng=np.random.default_rng(241217)
    w=np.vstack((np.ones(64),rng.multinomial(64,np.ones(64)/64,size=2000)))
    loss=(w@best).reshape(len(w),len(ids),len(COLS))/(w@n)[:,None]
    frac=res['active'].sum(0)/n.sum(0)
    assert n[:,1].sum()==84208 and np.all(n[:,0]==8192)
    out=[]
    for kind in KINDS:
        h=ids.index(kind)
        for control in ['keep','always',kind+'_donor']:
            j=ids.index(control)
            for u,k in enumerate(COLS):
                diff=loss[:,h,u]-loss[:,j,u]
                lo,hi=np.quantile(diff[1:],[.025,.975])
                out.append(dict(model=name,kind=kind,group=k,control=control,n=int(n[:,u].sum()),
                   coverage=frac[h,u],value=loss[0,h,u],reference=loss[0,j,u],
                   delta=diff[0],lo=lo,hi=hi,win=int(hi<0)))
    return out


def main():
    dst=ROOT/'a24'
    dst.mkdir(exist_ok=True)
    assert not (dst/'manifest.json').exists()
    out=[];checks=[];inputs={}
    for i,name in enumerate(['f10.3','f5b.4']):
        path=ROOT/f'a23_{i}'
        assert verify(path)['step']==.1
        inputs[name]=sha(path/'manifest.json')
        c=fit(path)
        res=score(path,c)
        np.savez(dst/f'policy_{i}.npz',**c)
        np.savez(dst/f'out_{i}.npz',**res)
        data=measures(name,res)
        out.extend(data)
        main=[r for r in data if r['kind']=='joint' and (r['group']=='all' or
                       (r['group']=='new' and r['control']!='always'))]
        assert len(main)==5
        checks.append(dict(model=name,required=5,passed=sum(r['win'] for r in main)))
    dump(dst/'summary.csv',out)
    dump(dst/'criteria.csv',checks)
    shutil.copy(__file__,dst)
    seal(dst,dict(sources=inputs,assets=sha(ROOT/'checks/a24_inputs.json'),
           blocks=64,unit=32,seed=241217,draws=2000))
    print(checks)


if __name__=='__main__':main()

