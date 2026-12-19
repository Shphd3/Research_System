"""Check condition position codes on the first read, using the same rephrased question."""
from common import *
from measure import OUT,store,immutable,verified
import e13,reword
from shared_change import sub
import pandas as pd
ARM=('Both','Novel')
VAR=['new','old','swap','mean','none','at37','at40','K','V']
def first_read(m,x,method):
    """Each query sees exactly two conditions. Place-based changes enter only at 44."""
    layer=m.layers()[0]
    u=m.tok_emb(x)+m.pos_emb(m.positions)
    fixed=m.tok_emb(x[:,[39,36]])
    native=m.pos_emb(torch.tensor([39,36]))
    old=m.pos_emb(torch.tensor([37,40]))
    shared=old.mean(0,keepdim=True).expand_as(old)
    candidates={'new':native,'old':old,'swap':old.flip(0),'mean':shared,'none':old*0,
                'at37':old[0].expand_as(old),'at40':old[1].expand_as(old)}
    k,v=(old,native) if method=='K' else (native,old) if method=='V' else (candidates[method],)*2
    mask=m.mask_at(0).clone()
    mask[0,0,44]=False
    mask[0,0,44,[39,36]]=True
    assert torch.where(mask[0,0,44])[0].tolist()==[36,39]
    # Compute all ordinary first-round outputs. Only the last word receives the new data.
    base=layer(u,mask)
    kval=u.clone();vval=u.clone()
    kval[:,[39,36]]=fixed+k;vval[:,[39,36]]=fixed+v
    q=layer.w_q(layer.ln_a(u));k0=layer.w_k(layer.ln_a(kval));v0=layer.w_v(layer.ln_a(vval))
    att=F.scaled_dot_product_attention(q[:,None],k0[:,None],v0[:,None],attn_mask=mask)[:,0]
    y=u+layer.w_o(att)
    out=y+layer.w_2(F.gelu(layer.w_1(layer.ln_m(y))))
    h=base.clone();h[:,44]=out[:,44]
    w=(q[:,44:45]*k0[:,[39,36]]).sum(2)/math.sqrt(q.shape[-1])
    prob=w.softmax(-1)[:,0]
    assert torch.equal(h[:,:44],base[:,:44])
    for j in range(1,4):
        h=m.layers()[j](h,m.mask_at(j))
    res=m.head(m.ln_o(h[:,-1]))
    assert torch.isfinite(res).all()
    return res,prob
@torch.no_grad()
def verify(m,prior,tr,seq,dest,world,arm,selection):
    assert np.array_equal(selection,prior['index'])
    z=prior['query_x'];x=prior['base_x']
    gold=prior['gold'];orig=prior['base_static']
    assert np.array_equal(seq['x'][selection],x) and np.array_equal(seq['y'][selection],gold)
    assert np.array_equal(reword.vary(x,False,True),z)
    loc=reword.locate(z,reword.types(tr['x']))
    assert np.array_equal(loc,prior['query_loc']) and np.array_equal(loc[-1],[39,36])
    ii=np.arange(len(x))
    assert ((z!=z[ii^1]).sum(1)==1).all() and ((z!=z[ii^8]).sum(1)==1).all()
    assert (z[:,39]!=z[ii^1,39]).all() and (z[:,36]!=z[ii^8,36]).all()
    ans=orig==gold
    g0=(ans.mean(),(ans&ans[ii^8]).mean(),(ans&ans[ii^1]).mean())
    data=dict(indices=selection,gold=gold,original=orig);r=[];hi=0
    for mth in VAR:
        rr=[];ss=[]
        for batch in torch.tensor(z).long().split(64):
            logits,prob=first_read(m,batch,mth)
            if mth in ['new','old','swap']:
                if mth!='swap':
                    check,_=reword.revised(m,batch,loc,dict(new='lex',old='align')[mth])
                else:
                    # reword.reverse flips the record end markers as well, which is out of scope here.
                    # Check this endpoint using a full block and keeping 44 other tokens untouched.
                    h=m.tok_emb(batch)+m.pos_emb(m.positions)
                    alt=h.clone()
                    alt[:,[39,36]]=m.tok_emb(batch[:,[39,36]])+m.pos_emb(torch.tensor([40,37]))
                    mask=m.mask_at(0).clone()
                    mask[0,0,44]=False;mask[0,0,44,[39,36]]=True
                    seq0=m.layers()[0](h,mask)
                    seq0[:,44]=m.layers()[0](alt,mask)[:,44]
                    for j in range(1,4):seq0=m.layers()[j](seq0,m.mask_at(j))
                    check=m.head(m.ln_o(seq0[:,-1]))
                hi=max(hi,(logits-check).abs().max().item())
                assert hi<1e-4 and torch.equal(logits.argmax(1),check.argmax(1)), (mth,hi)
            rr.append(logits);ss.append(prob)
        test=torch.cat(rr);p=test.argmax(1).numpy();att=torch.cat(ss).numpy()
        data[mth]=p.astype('i2');data['w_'+mth]=att
        if mth in ('new','old'):
            assert np.array_equal(p,prior['query_lex' if mth=='new' else 'query_align'])
        if mth in ('K','V'):
            assert np.array_equal(att,data['w_old' if mth=='K' else 'w_new'])
    for mth in VAR:
        pred=data[mth];ok=pred==gold
        b,i=[(ok&ok[ii^j]).mean() for j in [8,1]]
        att=data['w_'+mth]
        r.append(dict(world=world,arm=arm,kind=mth,n=len(x),acc=ok.mean(),branch=b,item=i,paired=(b+i)/2,
                      original=g0[0],original_b=g0[1],original_i=g0[2],base=(g0[1]+g0[2])/2,
                      attention=att.mean(),weight_error=np.abs(att-data['w_old']).mean()))
    f=dest/f'{world}_{arm}.npz';np.savez_compressed(f,**data)
    return r,dict(world=world,arm=arm,max_error=hi,file=str(f),sha256=sha(f))
def effects(f):
    a=[];c={}
    for arm in ARM:
        z=f[f.arm==arm].set_index(['kind','world']).sort_index()
        new=z.loc['new'];old=z.loc['old'];t=z.loc['mean']
        def ok(x):return (x.acc>=.7)&(x.branch>=.5)&(x['item']>=.5)
        base=(new.original>=.7)&(new.original_b>=.5)&(new.original_i>=.5)
        q={}
        for label,values in [('lift',t.paired-new.paired),('noninferior',t.paired-t.base),
                             ('K_minus_V',z.loc['K'].paired-z.loc['V'].paired)]:
            v=np.array(values)*100;n=len(v)
            lo,hi=np.quantile(np.random.default_rng(121637).choice(v,(20000,n)).mean(1),[.05/12,1-.05/12])
            good=int((base&ok(old if label=='K_minus_V' else t)).sum())
            yes=n==12 and good>=10 and (lo>-5 if label=='noninferior' else (lo>0 and (v>0).sum()>=10 and v.mean()>=5))
            opposite=bool(n==12 and good>=10 and hi<0 and (v<0).sum()>=10 and v.mean()<=-5)
            q[label]=bool(yes)
            a.append(dict(arm=arm,test=label,n=n,mean=v.mean(),low=lo,high=hi,pos=int((v>0).sum()),
                          neg=int((v<0).sum()),valid=good,support=bool(yes),opposite=opposite))
        c[arm]={'H36':q['lift'] and q['noninferior'],'H37':q['K_minus_V']}
    return a,c
def main(stage,at):
    torch.set_num_threads(2);t0=time.monotonic()
    eng=stage=='smoke'
    if eng:
        seeds=[82100];src=ROOT/'local-engineering/sm13a';ref=ROOT/'local-engineering/word-02'
        dest=ROOT/f'local-engineering/position-{at}';dest.mkdir()
    else:
        src=ROOT/'e13'/stage/at;cert=verified(src)
        manifest={p['path']:p['sha256'] for p in jload(ROOT/'registry'/(cert['outputs'][-2]+'.json'))['members']}
        dest=OUT/f'e13_position_{stage}_{at}';dest.mkdir(exist_ok=True)
        ref=OUT/f'e13_word_{stage}_{at}'
        seeds=[int(w.name) for w in sorted((src/stage).iterdir()) if w.is_dir()]
        assert len(seeds)==(4 if stage=='dev' else 12)
    book=pd.read_csv(ref/'restored.csv').set_index(['world','arm'])
    rows=[];checks=[]
    for seed in seeds:
        mat=e13.raw(seed,'dev' if eng else stage)
        for arm in ARM:
            tr,ev,digest=e13.inputs(mat,arm,seed)
            w=src/stage/str(seed)/arm
            ck=w/('s8.pt' if eng else 's8192.pt')
            if not eng:assert sha(ck)==manifest[str(ck)]
            s=torch.load(ck,map_location='cpu',weights_only=False)
            m=e13.factory(seed,arm).eval();m.load_state_dict(s['model'])
            assert s['input_sha']==digest and jload(w/'done.json')['final']==m.digest()
            f=ref/f'{seed}_{arm}.npz'
            assert sha(f)==book.loc[(seed,arm),'sha256']
            with np.load(f) as prior:
                r,c=verify(m,prior,tr,ev['rare'],dest,seed,arm,sub(ev,seed,eng))
            rows.extend(r);checks.append(c)
            print(seed,arm,'time',round(time.monotonic()-t0,1),'err',c['max_error'],flush=True)
    df=store(dest,'read',rows);store(dest,'restored',checks)
    v,dec=effects(df);pd.set_option('display.width',200)
    print(store(dest,'effects',v).round(3).to_string(index=False));immutable(dest/'decisions.json',dec)
    print(df.groupby(['arm','kind'])[['paired','attention','weight_error']].mean().round(4).to_string())
if __name__=='__main__':main(*sys.argv[1:])
