"""Retrospective audit of E08's full next-token loss. No reranking of the main test."""
from common import *
from measure import verified,OUT,store,immutable,load
from e08data import load_world, ALL, VERSIONS
from e08model import Prefix
from synthetic import init
from world import COMBOS
from position_cost import ROLES
import pandas as pd

@torch.no_grad()
def one(w,z,where,refs,vi,epoch):
    path=where/f'e{epoch}.pt'
    assert sha(path)==refs[str(path)]
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['world']==w.seed and state['variant']==VERSIONS[vi] and state['step']==168*epoch
    base=init(w.seed,'cpu')
    model=Prefix.restore(w,z,base,state)
    meta=np.load(where/'measure.npz')
    hist=meta['history'][:,epoch]
    examples=[];errors=[];checks=[]
    for form in ([3] if epoch==32 else [3,0,1,2]):
        bank=torch.as_tensor(z['bank'][vi,:,form,:],dtype=torch.long)
        raw=[];pred=[];weights=[]
        for ids in bank.split(24):
            logits,_,_,g=model.forward(ids[:,:-1])
            tok=ids[None,:,1:].expand(len(ALL),-1,-1)
            raw.append(F.cross_entropy(logits.flatten(0,2),tok.flatten(),reduction='none').view_as(tok))
            pred.append(logits[:,:,11].argmax(-1));weights.append(g)
        x=torch.cat(raw,1).numpy().astype(np.float64)
        p=torch.cat(pred,1).numpy()
        gate=torch.cat(weights,1).numpy()
        assert x.shape==(18,192,14) and np.isfinite(x).all()
        if form==3:
            shift=np.nonzero(p!=hist[:,:,2])
            gap0=float(np.max(np.abs(x[:,:,11]-hist[:,:,0])))
            gap1=float(np.max(np.abs(x.mean(-1)-hist[:,:,3])))
            gs=float(np.abs(gate-meta['final']).max()) if epoch==64 else None
            for i,t in zip(*shift):
                errors.append(dict(world=w.seed,rule=VERSIONS[vi],epoch=epoch,arm=ALL[i],cell=t,raw=hist[i,t,2],pred=p[i,t]))
            assert max(gap0,gap1)<.002
            checks.append(dict(world=w.seed,rule=VERSIONS[vi],epoch=epoch,n=p.size,changed=len(shift[0]),answer_error=gap0,all_error=gap1,route_max=gs))
        old=x[:,w.reg].mean(1);rare=x[:,w.rare].mean(1)
        weighted=.975*old+.025*rare
        reference=weighted[ALL.index('D22')]
        labels=ROLES.copy();labels[5],labels[9]=COMBOS[form]
        for j,arm in enumerate(ALL):
            for k,word in enumerate(labels):
                examples.append(dict(world=w.seed,rule=VERSIONS[vi],epoch=epoch,form=form,arm=arm,
                    position=k+1,word=word,old=old[j,k],rare=rare[j,k],loss=weighted[j,k],base=reference[k],
                    contribution=(weighted[j,k]-reference[k])/14))
    return examples,checks,errors

def run(at):
    root=ROOT/f'e08/confirm/{at}';cert=verified(root)
    refs={m['path']:m['sha256'] for k in cert['outputs'] if k.startswith('ckpt') and 'smoke' not in k for m in load(ROOT/'registry'/(k+'.json'))['members']}
    target=OUT/f'e08_positions_confirm_{at}';target.mkdir(exist_ok=True)
    items=[];checks=[];errors=[]
    for folder in sorted((root/'confirm').iterdir()):
        if not folder.is_dir():continue
        w,z=load_world(int(folder.name),'cpu')
        for vi,rule in enumerate(VERSIONS):
            for t in (32,64):
                a,b,c=one(w,z,folder/rule,refs,vi,t)
                items+=a;checks+=b;errors+=c
        print('verified',folder.name,flush=True)
    c=store(target,'validation',checks)
    immutable(target/'mismatches.json',errors)
    table=store(target,'tokens',items)
    assert len(table)==12*2*5*18*14
    src=OUT/f'e08_confirm_{at}'
    curves=pd.read_csv(src/'curves.csv')
    k=['rule','world','arm','epoch']
    u=table[table.form==3].groupby(k).loss.mean()
    v=curves[curves.epoch.isin([32,64])].set_index(k).sort_index().overall
    assert u.index.equals(v.index)
    err=float((u-v).abs().max());assert err<.002
    print('predictions',c.n.sum(),'changed',c.changed.sum(),'all',err,'max',c.all_error.max(),c.answer_error.max())
    # Average multiple assignments, never pool them as additional independent worlds.
    t=table.copy()
    t['arm']=t.arm.str.replace(r'^(Rand|Col)[123]$',r'\1',regex=True)
    collapsed=store(target,'contributions',t.groupby(['world','rule','epoch','form','arm','position','word'],as_index=False)[['loss','old','rare','base','contribution']].mean())
    f=pd.read_csv(src/'worlds.csv')
    pairs=[];omit=[];factors=[]
    trial=collapsed[(collapsed.epoch==64)&(collapsed.form==3)]
    for rule in VERSIONS:
        g=f[f.rule==rule].set_index(['arm','world']).sort_index()
        for name,arm in [('Col',b) for b in ['Rand','D22','C1','C01','F1','F01','Town','Stack']]+[('Town','D22')]:
            a=g.loc[name];b=g.loc[arm]
            d=b.wait-a.wait
            quality=a.overall-b.overall
            pos=trial[trial.rule==rule].pivot(index='world',columns=['arm','position'],values='loss')
            diff=(pos[name]-pos[arm])/14
            assert np.allclose(diff.sum(1),quality,atol=.002)
            for world,delta in quality.items():
                omit.append(dict(rule=rule,arm=name,ref=arm,world=world,observed=delta,excluding=quality.drop(world).mean(),mean=quality.mean()))
            for k in ['wait','stable','final','old','overall','old_ce','through','target_ce']:
                z=(a[k]-b[k]).to_numpy()
                lo,hi=np.quantile(np.random.default_rng(121653).choice(z,(20000,12)).mean(1),[.025,.975])
                pairs.append(dict(rule=rule,arm=name,ref=arm,field=k,mean=z.mean(),median=np.median(z),
                    low=lo,high=hi,pos=int((z>0).sum()),neg=int((z<0).sum())))
        raw=pd.read_csv(src/'raw.csv')
        r=raw[raw.rule==rule].set_index(['world','arm']).wait.unstack()
        for i in range(1,4):
            for j in range(1,4):
                diff=r[f'Rand{j}']-r[f'Col{i}']
                factors.extend(dict(rule=rule,world=w,col=i,rand=j,saved=x) for w,x in diff.items())
        print(rule,'Town minus D22')
        print(trial[(trial.rule==rule)&(trial.arm=='Town')].groupby('word').contribution.mean().round(6).to_string())
    store(target,'comparisons',pairs);store(target,'leaveout',omit);store(target,'assignments',factors)
    immutable(target/'replay.json',dict(endpoints=len(c),predictions=int(c.n.sum()),changed=len(errors),max_all=err,
        max_template=float(c.all_error.max()),max_answer=float(c.answer_error.max()),max_route=float(c.route_max.max())))
if __name__=='__main__':run(sys.argv[1])
