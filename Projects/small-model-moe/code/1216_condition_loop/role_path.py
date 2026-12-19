"""Messages from the trained query-specific embedding vs the record embedding."""
from common import *
from measure import OUT,verified,store,immutable
import e12,e14
from e11_rounds import caches,blended
import pandas as pd
labels=['A','K','V','KV','later','laterK','laterV','B']
@torch.no_grad()
def audit(model,d,world,run,out,prior,nz=64):
    n=len(d['y'])
    assert n%16==0 and n>=16*nz
    indices=(((np.arange(nz)*(n//16))//nz)[:,None]*16+np.arange(16)).reshape(-1)
    tbl=d['table'][indices]
    assert (tbl.reshape(-1,16)==tbl.reshape(-1,16)[:,:1]).all() and len(np.unique(tbl))==nz
    x=torch.as_tensor(d['x'][indices]).long()
    gold=d['y'][indices];yn=torch.as_tensor(gold).long()
    rule=torch.zeros((4,8,2,44),dtype=torch.bool)
    for i in range(8):
        rule[0,i,0,37]=bool(i&1)
        rule[0,i,1,37]=bool(i&2)
        rule[1:,i]=bool(i&4)
    vals=[];errors=[];drift=[]
    for batch in x.split(64):
        model.tok_emb.on=True;b,hb=model(batch,True)
        model.tok_emb.on=False;a,ha=model(batch,True)
        model.tok_emb.on=True
        assert torch.equal(ha[0][:,:37],hb[0][:,:37]) and torch.equal(ha[0][:,38:],hb[0][:,38:])
        mix=blended(model,ha[0][:,-1],caches(model,ha),caches(model,hb),rule)
        assert torch.isfinite(mix).all()
        for j,v in [(0,a),(7,b)]:
            err=(v-mix[:,j]).abs().max().item()
            assert err<1e-4 and torch.equal(v.argmax(1),mix[:,j].argmax(1)),(world,err)
            errors.append(err)
        vals.append(mix)
    scores=torch.cat(vals)
    ceiling=float(max(errors))
    pred=scores.argmax(-1).numpy()
    ce=-scores.log_softmax(-1).gather(2,yn[:,None,None].expand(-1,8,1)).squeeze(-1).numpy()
    assert np.array_equal(prior['table'][indices],tbl) and np.array_equal(prior['gold'][indices],gold)
    orig=prior['pred'][indices]
    drift=np.flatnonzero(pred[:,7]!=orig)
    changes=int(np.sum((pred[:,7]==gold)!=(orig==gold)))
    dmax=0.
    for k in drift:
        i,j=int(pred[k,7]),int(orig[k])
        gap=float(scores[k,7,i]-scores[k,7,j])
        assert gap<1e-4,(world,indices[k],gap)
        dmax=max(dmax,gap)
    dest=out/f'path_{world}.npz'
    assert not dest.exists()
    np.savez_compressed(dest,pred=pred,gold=gold,ce=ce,table=tbl,indices=indices,labels=labels,native=orig)
    rows=[]
    for j,l in enumerate(labels):
        y=pred[:,j]==gold
        paired=[(y&y[np.arange(len(y))^bit]).mean() for bit in [1,8]]
        rows.append(dict(world=world,arm=run,slot=j,model=l,acc=y.mean(),item=paired[0],branch=paired[1],loss=ce[:,j].mean(),n=len(y)))
    return rows,dict(world=world,arm=run,n=len(indices),max_err=ceiling,cross=len(drift),cross_accuracy=changes,cross_margin=dmax,file=str(dest),sha256=sha(dest))
def main(e,stage,at):
    torch.set_num_threads(2)
    arm='IU' if e=='e12' else 'JU'
    module=e12 if e=='e12' else e14
    if stage=='smoke':
        seed=82300
        raw=module.raw(seed,'dev')
        _,ev,_=module.inputs(raw,arm,seed)
        m=module.factory(seed,arm);m.eval()
        z=ROOT/'local-engineering/sm14a/smoke/82300/JU'
        m.load_state_dict(torch.load(z/'s8.pt',map_location='cpu',weights_only=False)['model'])
        target=ROOT/f'local-engineering/role-{at}';target.mkdir()
        print(audit(m,{k:v[:64] for k,v in ev['rare'].items()},seed,arm,target,np.load(z/'rare_smoke.npz'),4)[1])
        return
    src=ROOT/e/stage/at;cert=verified(src)
    manifest={p['path']:p['sha256'] for p in jload(ROOT/'registry'/(cert['outputs'][-2]+'.json'))['members']}
    out=OUT/f'{e}_role_{stage}_{at}';out.mkdir(exist_ok=True)
    rows=[];checks=[]
    for w in sorted(x for x in (src/stage).iterdir() if x.is_dir()):
        seed=int(w.name);ref=w/arm
        model=module.factory(seed,arm);model.eval()
        ck=ref/'s8192.pt'
        assert sha(ck)==manifest[str(ck)]
        data=torch.load(ck,map_location='cpu',weights_only=False)
        raw=module.raw(seed,stage);_,ev,digest=module.inputs(raw,arm,seed)
        assert data['input_sha']==digest
        model.load_state_dict(data['model'])
        assert model.digest()==jload(ref/'done.json')['final']
        a,b=audit(model,ev['rare'],seed,arm,out,np.load(ref/'rare_8192.npz'))
        rows.extend(a);checks.append(b)
        print('verified',seed,b['max_err'],b['cross'],flush=True)
    f=store(out,'paths',rows)
    store(out,'restored',checks)
    x=f.pivot(index='world',columns='model',values='item').sort_index()
    d=(x.V-x.K)*100;n=len(d)
    lo,hi=np.quantile(np.random.default_rng(121630).choice(d.to_numpy(),(20000,n)).mean(1),[.025,.975])
    h=dict(n=n,mean=d.mean(),pos=int((d>0).sum()),neg=int((d<0).sum()),low=lo,high=hi,base=int((x.B>=.5).sum()))
    h['pass']=bool(n==12 and h['pos']>=10 and h['base']>=10 and h['mean']>=5 and lo>0)
    immutable(out/'H30.json',h)
    print(x.mean().round(5));print(h)
if __name__=='__main__':main(*sys.argv[1:])
