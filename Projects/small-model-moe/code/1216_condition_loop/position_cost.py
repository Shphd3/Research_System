"""Fixed endpoint check. Where is the whole-sentence CE from? All worlds retained."""
from common import *
from measure import verified,OUT,store,bootstrap
from e05data import load as load05
from e05model import Compare
from e06data import load_world as load06
from e06 import replay
from synthetic import init
import pandas as pd
ROLES=['In','town',',','the','job','enters','the','depot','and','collects','the','object','.','EOS']
@torch.no_grad()
def one(loc,exp,stage,refs,epoch,form=3):
    dest=loc/'P3';p=dest/f'e{epoch}.pt';w0=int(loc.name)
    assert sha(p)==refs[str(p)]
    a=torch.load(p,map_location='cpu',weights_only=False)
    gate=jload(dest/'completed.json')
    prior=np.load(dest/'measure.npz')['history'][:,epoch]
    w,z=(load05 if exp=='e05' else load06)(w0,stage,'cpu')
    m=init(w0,'cpu')
    if exp=='e05':
        f=Compare(w,m,z,a['bases'],gate['base'])
        assert f.names==a['names'] and f.base==a['base'] and torch.equal(a['gates'],f.lut)
        f.p=a['model'];f.D=a['D']
    else:f=replay(w,z,m,a,gate['base'])
    pred=[];byword=[]
    for x in w.bank[form::4].split(24):
        if exp=='e05':log=f.forward(x[:,:-1])[0]
        else:
            scores,_,_,_,mark,key=f.forward(x[:,:-1],True)
            plain=scores[f.base].clone()
            plain[torch.arange(len(plain)),11,f.default[key%16]]-=30*mark.float()
            log=torch.cat([scores,plain[None]],0)
        gold=x[None,:,1:].expand(len(log),-1,-1)
        ce=F.cross_entropy(log.flatten(0,2),gold.reshape(-1),reduction='none').view_as(gold)
        byword.append(ce.numpy())
        pred.append(log[:,:,11].argmax(-1).numpy())
    loss=np.concatenate(byword,1).astype(float)
    changed=(np.concatenate(pred,1)!=prior[:,:,2]).sum()
    maxold=np.max(np.abs(loss[:,:,11]-prior[:,:,0]))
    maxall=np.max(np.abs(loss.mean(-1)-prior[:,:,3]))
    assert np.isfinite(loss).all()
    if form==3:assert maxold<.002 and maxall<.002
    # Never use positions or groups to select an example or a model.
    old=loss[:,w.reg].mean(1);rare=loss[:,w.rare].mean(1)
    a0=.975*old+.025*rare
    nm=gate['arms']
    assert len(nm)==len(a0)
    b=f.base
    rows=[]
    for i,arm in enumerate(nm):
        for j,word in enumerate(ROLES):
            rows.append(dict(world=w0,arm=arm,index=j+1,token=word,old=old[i,j],rare=rare[i,j],loss=a0[i,j],
               ref=nm[b],base=a0[b,j],difference=a0[i,j]-a0[b,j],contribution=(a0[i,j]-a0[b,j])/14.))
    return rows,dict(world=w0,changed=int(changed),n=192*len(nm),peak_ce=maxold,peak_all=maxall)
def run(exp,stage,attempt,forms=None):
    torch.set_num_threads(2)
    src=ROOT/exp/stage/attempt
    cert=verified(src)
    refs={v['path']:v['sha256'] for v in jload(ROOT/'registry'/(cert['outputs'][-2]+'.json'))['members']}
    dst=OUT/f'{exp}_{stage}_{attempt}'
    c=pd.read_csv(dst/('p3.csv' if exp=='e05' else 'online.csv')).set_index(['world','arm'])
    if forms=="forms":
        from world import COMBOS
        out=[]
        for loc in sorted((src/stage).glob('*')):
            if not loc.is_dir():continue
            for i in [3,0,1,2]:
                x,t=one(loc,exp,stage,refs,64,i)
                for z in x:
                    if z["index"]==6:z["token"]=COMBOS[i][0]
                    if z["index"]==10:z["token"]=COMBOS[i][1]
                    z.update(form=i,phrase=' + '.join(COMBOS[i]))
                out.extend(x)
        d=store(dst,'forms',out)
        orig=pd.read_csv(dst/'position.csv')
        q=d[d.form==3]
        assert (orig[['world','index','arm']].values==q[['world','index','arm']].values).all()
        assert np.allclose(orig.loss,q.loss,atol=1e-7)
        u=d[d["index"]==11]
        print(u[u.arm.isin(['o_Select','k_Select','Town','Together','Apart'])].groupby(['arm','form']).difference.agg(['mean','min','max']).round(6))
        return
    rows=[];aud=[]
    for loc in sorted((src/stage).glob('*')):
        if not loc.is_dir():continue
        x,d=one(loc,exp,stage,refs,64)
        rows.extend(x);aud.append(d)
    v=store(dst,'position',rows)
    a=store(dst,'position_check',aud)
    print('replayed',a.n.sum(),a.changed.sum(),a.peak_ce.max(),a.peak_all.max())
    z=v.groupby(['world','arm']).loss.mean()
    assert len(z)==len(c) and (z-c.overall).abs().max()<1e-4
    by=v.groupby(['world','arm']).contribution.sum().unstack()
    limits=[]
    for name in by:
        d=by[name];values=(d.sum()-d)/(len(d)-1)
        m=v[v.arm==name].groupby(['index','token']).contribution.mean()
        at=m.abs().idxmax()
        limits.append(dict(arm=name,n=len(d),mean=d.mean(),median=d.median(),dmin=d.min(),dmax=d.max(),loo_min=values.min(),loo_max=values.max(),
                           top=at[0],role=at[1],top_contribution=m[at],ans=m[(12,'object')]))
    limits=store(dst,'position_support',limits)
    print(limits.loc[limits.arm.isin(['o_Select','k_Select','o_Shuffle','Together','Town','Apart','TownBlind','Bias','Suppress'])].round(5).to_string(index=False))
if __name__=='__main__':run(*sys.argv[1:])
