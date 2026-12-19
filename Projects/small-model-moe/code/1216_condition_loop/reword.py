"""Same facts in unseen orders. Five first-round receivers, frozen weights."""
from common import *
import pandas as pd
import e13
from shared_change import sub
from measure import OUT,store,verified,immutable
from data import CODE,IDS
END=CODE.tolist()+[44]
ORD=np.array([[r-5,r-3] for r in CODE]+[[37,40]])
ARM=('Both','Novel')
def types(x):
    # Use training tokens alone. No codes, validation texts, or outcome scores.
    a=[np.unique(x[:,k]) for k in [ORD[:-1,0],ORD[:-1,1],ORD[-1,0],ORD[-1,1]]]
    assert list(map(len,a))==[8,16,16,16] and np.array_equal(a[1],a[2]) and np.intersect1d(a[1],a[3]).size==0
    assert len(np.unique(np.concatenate(a)))==40
    return [a[:2]]*4+[a[2:]]
def locate(x,buckets):
    found=[]
    for f,(a,b) in enumerate(buckets):
        stop=END[f];start=stop-6 if f<4 else 33
        v=x[:,start:stop]
        ans=[]
        for s in (a,b):
            ok=np.isin(v,s)
            assert (ok.sum(1)==1).all()
            pos=np.argmax(ok,axis=1)+start
            # All examples in each test use one syntax. Never infer positions across examples.
            assert pos.min()==pos.max()
            ans.append(int(pos[0]))
        assert len(set(ans))==2 and max(ans)<stop
        found.append(ans)
    return np.array(found)
def vary(x,records,query):
    z=x.copy()
    if records:
        for r in CODE:
            z[:,r-6]=IDS['The'];z[:,r-5]=x[:,r-3]
            z[:,r-4]=IDS['at'];z[:,r-3]=x[:,r-5]
        assert np.array_equal(z[:,CODE-5],x[:,CODE-3])
        assert np.array_equal(z[:,CODE-3],x[:,CODE-5])
    if query:
        z[:,33:41]=x[:,[33,34,39,40,35,36,37,38]]
        assert np.array_equal(np.sort(x[:,33:],1),np.sort(z[:,33:],1))
    assert np.array_equal(z[:,CODE],x[:,CODE]) and np.array_equal(z[:,41:],x[:,41:])
    return z
def revised(m,x,pos,method):
    h=m.tok_emb(x)+m.pos_emb(m.positions)
    layers=m.layers()
    mask=m.mask_at(0).clone()
    if method!='static':
        for row,loc in zip(END,pos.tolist()):
            mask[0,0,row]=False;mask[0,0,row,loc]=True
    assert not mask.triu(1).any() and (mask[0,0,END].sum(1)==2).all()
    first=layers[0](h,mask)
    if method in ['align','reverse']:
        old=ORD if method=='align' else ORD[:,::-1].copy()
        # Only use the aligned messages at the five specified receivers.
        # Receiver embeddings themselves are not among the ten adjusted field embeddings.
        assert not set(pos.flatten())&set(END) and len(set(pos.flatten()))==10
        adapted=h.clone()
        adapted[:,pos.flatten()]=m.tok_emb(x[:,pos.flatten()])+m.pos_emb(torch.tensor(old.flatten()))
        first[:,END]=layers[0](adapted,mask)[:,END]
    h=first
    for j in range(1,4):
        h=layers[j](h,m.mask_at(j))
    return m.head(m.ln_o(h[:,-1])),first[:,END]
@torch.no_grad()
def audit(m,tr,ev,seed,arm,dst,prior,engineering,stage,at):
    table=ev['rare'];sel=sub(ev,seed,engineering)
    if not engineering:
        with np.load(OUT/f'e13_shared_{stage}_{at}'/f'{seed}_{arm}.npz') as ref:
            assert np.array_equal(ref['indices'],sel)
    x=table['x'][sel];gold=table['y'][sel];ii=np.arange(len(sel))
    assert np.array_equal(prior['gold'][sel],gold) and np.array_equal(prior['table'][sel],table['table'][sel])
    vocabulary=types(tr['x'])
    assert np.array_equal(ORD,locate(x,vocabulary))
    native=[];first=[]
    for batch in torch.tensor(x).long().split(64):
        y,h=m(batch,True)
        native.append(y);first.append(h[1][:,END])
    native=torch.cat(native);first=torch.cat(first)
    ref=native.argmax(-1).numpy();drift=np.flatnonzero(ref!=prior['pred'][sel])
    errors=[];r=[];proof=dict(index=sel,table=table['table'][sel],gold=gold,ref=ref,drift=sel[drift])
    for v,rec,ask in [('base',False,False),('record',True,False),('query',False,True),('both',True,True)]:
        z=vary(x,rec,ask)
        pos=locate(z,vocabulary)
        assert np.array_equal(z[:,pos.flatten()],x[:,ORD.flatten()])
        assert (z[:,END]==x[:,END]).all()
        proof[v+'_x']=z;proof[v+'_loc']=pos
        for method in ['static','lex','align']+(['reverse'] if v=='both' else []):
            if method=='lex' and v=='record':
                assert np.array_equal(np.sort(pos,axis=1),np.sort(ORD,axis=1))
            batches=[];reads=[]
            for batch in torch.tensor(z).long().split(64):
                res,hidden=revised(m,batch,pos,method)
                batches.append(res);reads.append(hidden)
            out=torch.cat(batches);a=torch.cat(reads)
            assert torch.isfinite(out).all()
            pred=out.argmax(-1).numpy()
            if v=='base':
                errors.append((native-out).abs().max().item())
                assert np.array_equal(pred,ref)
            if method=='align':
                errors.append((first-a).abs().max().item())
            if method=='lex' and v=='record':
                assert np.array_equal(pred,proof['record_static'])
            assert max(errors)<1e-4,errors
            proof[v+'_'+method]=pred.astype('i2')
            y=pred==gold
            b,i=[(y&y[ii^u]).mean() for u in (8,1)]
            r.append(dict(world=seed,arm=arm,style=v,read=method,n=len(sel),coverage=1,acc=y.mean(),branch=b,item=i,
                          paired=(b+i)/2,loss=-out.log_softmax(1)[ii,gold.astype('i8')].mean().item(),changed=(pred!=ref).sum()))
    file=dst/f'{seed}_{arm}.npz'
    np.savez_compressed(file,**proof)
    return r,dict(world=seed,arm=arm,n=len(sel),max_error=max(errors),drift=len(drift),file=str(file),sha256=sha(file))
def compute(df):
    out=[];criteria={}
    for arm in ARM:
        u=df[df.arm==arm].set_index(['style','read','world']).sort_index()
        orig=u.loc[('base','static')]
        q=u.loc[('both','lex')]
        static=u.loc[('both','static')]
        guards=lambda a: (a.acc>=.70)&(a.branch>=.50)&(a['item']>=.50)
        qualified={}
        for f,alt,ctrl in [('record',u.loc[('record','static')],orig),('gain',q,static),('retain',q,orig)]:
            a=(alt.paired-ctrl.paired).to_numpy()*100
            lo,hi=np.quantile(np.random.default_rng(121635).choice(a,size=(20000,len(a))).mean(1),[.05/12,1-.05/12])
            good=int((guards(orig)&guards(alt)).sum())
            pass0=bool(len(a)==12 and good>=10 and (lo>-5 if f!='gain' else (lo>0 and (a>0).sum()>=10 and a.mean()>=5)))
            out.append(dict(arm=arm,test=f,n=len(a),mean=a.mean(),low=lo,high=hi,pos=int((a>0).sum()),neg=int((a<0).sum()),valid=good,support=pass0))
            qualified[f]=pass0
        criteria[arm]=dict(H34=qualified['record'],H35=qualified['gain'] and qualified['retain'])
    return out,criteria
def run(stage,at):
    torch.set_num_threads(2);beg=time.monotonic()
    eng=stage=='smoke'
    if eng:
        seeds=[82100];src=ROOT/'local-engineering/sm13a'
        dest=ROOT/f'local-engineering/word-{at}';dest.mkdir()
    else:
        src=ROOT/'e13'/stage/at;cert=verified(src)
        manifest={p['path']:p['sha256'] for p in jload(ROOT/'registry'/(cert['outputs'][-2]+'.json'))['members']}
        dest=OUT/f'e13_word_{stage}_{at}';dest.mkdir(exist_ok=True)
        seeds=[int(w.name) for w in sorted((src/stage).iterdir()) if w.is_dir()]
        assert len(seeds)==(4 if stage=='dev' else 12)
    r=[];checks=[]
    for seed in seeds:
        raw=e13.raw(seed,'dev' if eng else stage)
        for arm in ARM:
            tr,ev,digest=e13.inputs(raw,arm,seed)
            w=src/stage/str(seed)/arm
            ck=w/('s8.pt' if eng else 's8192.pt')
            if not eng:assert sha(ck)==manifest[str(ck)]
            s=torch.load(ck,map_location='cpu',weights_only=False)
            m=e13.factory(seed,arm).eval();m.load_state_dict(s['model'])
            assert digest==s['input_sha'] and m.digest()==jload(w/'done.json')['final']
            with np.load(w/('rare_smoke.npz' if eng else 'rare_8192.npz')) as prior:
                a,g=audit(m,tr,ev,seed,arm,dest,prior,eng,stage,at)
            r.extend(a);checks.append(g)
            print(seed,arm,'time',round(time.monotonic()-beg,2),'err',g['max_error'],'drift',g['drift'],flush=True)
    df=store(dest,'read',r)
    store(dest,'restored',checks)
    a,g=compute(df)
    print(store(dest,'effects',a).round(3).to_string(index=False))
    immutable(dest/'decisions.json',g);print(g)
    print(df.groupby(['arm','style','read'])[['acc','branch','item','paired']].mean().round(4).to_string())
if __name__=='__main__':
    stage,at=sys.argv[1:]
    run(stage,at)
