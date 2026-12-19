"""E09 post hoc check of individual failures and frozen inference only."""
from common import *
from e09data import load_world,ALL,VERSIONS
from e09model import Writes
from measure import verified,OUT,store,immutable,load
from synthetic import init
import pandas as pd

@torch.no_grad()
def run(at):
    torch.set_num_threads(3)
    root=ROOT/f'e09/confirm/{at}';cert=verified(root)
    refs={m['path']:m['sha256'] for k in cert['outputs'] if k.startswith('ckpt') and 'smoke' not in k for m in load(ROOT/'registry'/(k+'.json'))['members']}
    target=OUT/f'e09_health_confirm_{at}';target.mkdir(exist_ok=True)
    records=[];epochs=[];checks=[];errors=[]
    for folder in sorted((root/'confirm').iterdir()):
        if not folder.is_dir():continue
        w,z=load_world(int(folder.name),'cpu')
        for vi,rule in enumerate(VERSIONS):
            where=folder/rule
            with np.load(where/'measure.npz') as f:
                orig=f['history'];r=f['rare'];c=f['reg']
            assert orig.shape==(28,65,192,4) and len(r)==42 and len(c)==150
            keys=[dict(world=w.seed,rule=rule,arm=a,policy=a if i==0 else a[:-1],draw=0 if i==0 else int(a[-1])) for i,a in enumerate(ALL)]
            assert np.array_equal(orig[...,2]==z['bank'][vi,:,3,12],orig[...,1])
            for j,v in enumerate(orig):
                for t,h in enumerate(v[1:],1):
                    epochs.append(dict(keys[j],epoch=t,old_n=int(h[c,1].sum()),rare_n=int(h[r,1].sum()),
                        old_ce=float(h[c,0].mean()),rare_ce=float(h[r,0].mean()),distinct=len(np.unique(h[c,2])),
                        top_count=int(np.bincount(h[c,2].astype(int)).max())))
            for t in [32,64]:
                path=where/f'e{t}.pt'
                assert sha(path)==refs[str(path)]
                s=torch.load(path,map_location='cpu',weights_only=False)
                assert s['world']==w.seed and s['variant']==rule and s['step']==168*t
                p=Writes.restore(w,z,init(w.seed,'cpu'),s)
                for form in [3,0,1,2]:
                    ids=torch.as_tensor(z['bank'][vi,:,form,:],dtype=torch.long)
                    a=p.evaluate(ids)[0].numpy()
                    b=p.evaluate(ids,'off')[0].numpy()
                    assert np.allclose(a[0],b[0],atol=1e-6)
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    if form==3:
                        mismatch=np.nonzero(a[:,:,2]!=orig[:,t,:,2])
                        for i,cell in zip(*mismatch):
                            errors.append(dict(keys[i],epoch=t,cell=cell,raw=orig[i,t,cell,2],pred=a[i,cell,2]))
                        gap=float(np.max(np.abs(a[:,:,[0,3]]-orig[:,t,:][:,:,[0,3]])))
                        assert gap<.002,gap
                        checks.append(dict(world=w.seed,rule=rule,epoch=t,n=a.shape[0]*192,changed=len(mismatch[0]),max_loss=gap))
                    for j,(u,v) in enumerate(zip(a,b)):
                        row=dict(keys[j],epoch=t,form=form)
                        for tag,ix in [('old',c),('rare',r)]:
                            x=u[ix,1].astype(bool);y=v[ix,1].astype(bool)
                            row.update({tag:int(x.sum()),tag+'_off':int(y.sum()),tag+'_found':int((~x&y).sum()),tag+'_lost':int((x&~y).sum()),
                                tag+'_ce':float(u[ix,0].mean()),tag+'_off_ce':float(v[ix,0].mean())})
                        records.append(row)
        print('verified',w.seed,flush=True)
    f=store(target,'epochs',epochs)
    key=['world','rule','arm','policy','draw']
    z=f.groupby(key,as_index=False).agg(worst=('old_n','min'),last=('old_n','last'),rare_last=('rare_n','last'),
            dips=('old_n',lambda x:int((x<135).sum())),deep=('old_n',lambda x:int((x<75).sum())))
    store(target,'worlds',z)
    raw=pd.read_csv(OUT/f'e09_confirm_{at}/curve.csv').sort_values(key+['epoch'])
    zz=f.sort_values(key+['epoch'])
    assert len(z)==672 and len(f)==len(raw)==672*64 and len(records)==672*8
    assert zz[key+['epoch']].reset_index(drop=True).equals(raw[key+['epoch']].reset_index(drop=True))
    assert np.array_equal(zz.old_n,np.rint(raw.old*150)) and np.array_equal(zz.rare_n,np.rint(raw.rare*42))
    a=store(target,'replays',records);b=store(target,'checks',checks)
    immutable(target/'mismatch.json',errors)
    print('predictions',b.n.sum(),'changes',b.changed.sum(),'max loss error',b.max_loss.max())
    print(z[z['last']<135].to_string(index=False))
    print('ever vs last',[(k,int((z.worst<k).sum()),int((z['last']<k).sum())) for k in (135,75)])
if __name__=='__main__':run(sys.argv[1])
