"""Assess early readout vs message arrival, and retest E11's last-screening experiment."""
from common import *
from measure import OUT,store,immutable,verified
from readout import all_scores,prefix_masks,POS,fourth_cache,last_logits
import e13
import pandas as pd
ARMS=['Both','Rec']
PROBES={'noA2':([1],[]),'noA3':([2],[]),'noA4':([3],[]),'noF3':([],[2]),'noF4':([],[3]),
        'noA34':([2,3],[]),'noF34':([],[2,3]),'skip34':([2,3],[2,3])}
def head(m,h):return m.head(m.ln_o(h[:,-1]))
def rewrite(m,hs,start,atten,feed):
    # Reuse the 44 unchanged prefix states. Keep the same B x 45 x 96 native shapes.
    state=hs[start][:,-1:]
    for t in range(start,4):
        x=torch.cat((hs[t][:,:-1],state),1)
        layer=m.layers()[t]
        if t not in atten:
            h=layer.ln_a(x)
            q,k,v=[w(h)[:,None] for w in (layer.w_q,layer.w_k,layer.w_v)]
            a=F.scaled_dot_product_attention(q,k,v,attn_mask=m.mask_at(t))[:,0]
            x=x+layer.w_o(a)
        if t not in feed:x=x+layer.w_2(F.gelu(layer.w_1(layer.ln_m(x))))
        state=x[:,-1:]
    return head(m,state)
def compare(m,hs,outputs,x,dst):
    s=all_scores(m,hs)
    mask=prefix_masks(x,s[2]);g=torch.arange(len(x))
    rows=x[:,2:33:8]
    mask['Hint']=rows==rows[g,dst][:,None]
    cache=fourth_cache(m,hs)
    preds={'base':s[3].argmax(-1)}
    errors=[]
    for tag in ('F','G','Hint'):
        subset=mask[tag]
        assert (subset.sum(1)==2).all()
        # Primary mask readout recomputes the complete last block.
        allowed=m.mask_at(3).expand(len(x),-1,-1,-1).clone()
        allowed[:,0,-1,POS]=subset
        block=m.layers()[3](hs[3],allowed)
        assert torch.equal(block[:,:-1],hs[4][:,:-1])
        outputs[tag]=head(m,block)
        preds[tag]=s[3].masked_fill(~subset,-torch.inf).argmax(1)
        _,q=last_logits(m,cache,mask=subset)
        diff=(q[:,0]-outputs[tag]).abs().max().item()
        errors.append(diff)
        assert diff<1e-4 and torch.equal(q[:,0].argmax(1),outputs[tag].argmax(1)),(tag,diff)
    return preds,max(errors)
@torch.no_grad()
def one(m,d,seed,arm,ref,reg,dst,smoke):
    n=64 if smoke else len(d['y'])
    assert n%16==0
    y=d['y'][:n];t=d['target'][:n];ii=np.arange(n)
    assert np.array_equal(ref['gold'],y) and np.array_equal(ref['table'],d['table'][:n])
    assert (y==y[ii^2]).all() and (t==t[ii^2]).all()
    outputs={};ranks={};allerr=[];changes=[];gaps=[]
    for start in range(0,n,128):
        x=torch.tensor(d['x'][start:min(start+128,n)]).long()
        a=torch.tensor(t[start:start+len(x)]).long()
        v,hs=m(x,True)
        block={f'after{i}':head(m,hs[i]) for i in range(1,5)}
        for name,(skip,ff) in PROBES.items():
            block[name]=rewrite(m,hs,min(skip+ff),skip,ff)
        for u,b in [(v,block['after4']),(v,rewrite(m,hs,1,[],[])),(block['after2'],block['skip34'])]:
            diff=(u-b).abs().max().item()
            assert diff<1e-4 and torch.equal(u.argmax(1),b.argmax(1))
            allerr.append(diff)
        scores,error=compare(m,hs,block,x,a)
        allerr.append(error)
        for key,z in scores.items():ranks.setdefault(key,[]).append(z.numpy().astype('i1'))
        for key,z in block.items():
            assert torch.isfinite(z).all()
            outputs.setdefault(key,[]).append(z.argmax(1).numpy().astype('i2'))
        here=outputs['after4'][-1]
        old=ref['pred'][start:start+len(x)]
        for k in np.flatnonzero(here!=old):
            changes.append(start+int(k));gaps.append(float(v[k,here[k]]-v[k,old[k]]))
    results={k:np.concatenate(v) for k,v in outputs.items()}
    choice={k:np.concatenate(v) for k,v in ranks.items()}
    rows=[]
    for kind,source,gold in [('answer',results,y),('row',choice,t)]:
        for label,p in source.items():
            ok=p==gold
            rows.append(dict(world=seed,arm=arm,kind=kind,mode=label,n=n,hits=ok.sum(),rate=ok.mean(),
                             branch=(ok&ok[ii^8]).mean(),item=(ok&ok[ii^1]).mean()))
    out=dst/f'{seed}_{arm}.npz'
    np.savez_compressed(out,gold=y,target=t,**results,**{'row_'+k:v for k,v in choice.items()},changes=changes,gaps=gaps)
    return rows,dict(world=seed,arm=arm,regular=reg,n=n,max_err=max(allerr),drift=len(changes),max_gap=max(gaps+[0]),
                     file=str(out),sha256=sha(out))
def effects(r,check):
    out=[];dec={}
    for arm in ARMS:
        a=r[r.arm==arm].set_index(['kind','mode','world']).sort_index()
        z=a.loc[('answer','after4')]
        reg=check[check.arm==arm].set_index('world').sort_index().regular
        ready=(z.rate>=.7)&(z.branch>=.5)&(z['item']>=.5)
        old=(z.branch>=.5)&(reg>=.7)&(a.loc[('row','base')].rate>=.5)
        dec[arm]={}
        for tag,kind,k,b in [('H38','answer','after4','after2'),('H39','answer','noA34','noF34'),
                            ('H3','row','G','F'),('H3a','answer','G','F')]:
            good=int((old if tag in ('H3','H3a') else ready).sum())
            v=(a.loc[(kind,k)].rate-a.loc[(kind,b)].rate).to_numpy()*100;n=len(v)
            lo,hi=np.quantile(np.random.default_rng(121638).choice(v,(20000,n)).mean(1),[.05/16,1-.05/16])
            ceiling=bool(1-a.loc[(kind,b)].rate.mean()<.05) if k=='G' else False
            eligible=n==12 and good>=10
            pos=bool(eligible and (v>0).sum()>=10 and lo>0 and v.mean()>=5)
            neg=bool(eligible and (v<0).sum()>=10 and hi<0 and v.mean()<=-5)
            item=dict(arm=arm,name=tag,kind=kind,left=k,right=b,n=n,mean=v.mean(),low=lo,high=hi,
                         pos=int((v>0).sum()),neg=int((v<0).sum()),available=good,limit=ceiling,
                         positive=pos,negative=neg,small=bool(eligible and lo>-5 and hi<5))
            dec[arm][tag]=item;out.append(item)
    return out,dec
def main(stage,at):
    torch.set_num_threads(2);beg=time.monotonic();eng=stage=='smoke'
    if eng:
        src=ROOT/'local-engineering/sm13a';dest=ROOT/f'local-engineering/late-{at}';dest.mkdir()
        seeds=[82100]
    else:
        src=ROOT/'e13'/stage/at;cert=verified(src)
        manifest={p['path']:p['sha256'] for p in jload(ROOT/'registry'/(cert['outputs'][-2]+'.json'))['members']}
        dest=OUT/f'e13_late_{stage}_{at}';dest.mkdir(exist_ok=True)
        seeds=[int(w.name) for w in sorted((src/stage).iterdir()) if w.is_dir()]
        assert len(seeds)==(4 if stage=='dev' else 12)
    rows=[];checks=[]
    for w in seeds:
        mat=e13.raw(w,'dev' if eng else stage);_,ev,digest=e13.inputs(mat,'Both',w)
        for arm in ARMS:
            folder=src/stage/str(w)/arm;ck=folder/('s8.pt' if eng else 's8192.pt')
            if not eng:assert sha(ck)==manifest[str(ck)]
            m=e13.factory(w,arm).eval()
            state=torch.load(ck,map_location='cpu',weights_only=False)
            m.load_state_dict(state['model'])
            assert state['input_sha']==digest and m.digest()==jload(folder/'done.json')['final']
            if eng:reg=0.
            else:
                with np.load(folder/'regular_8192.npz') as q:reg=(q['pred']==q['gold']).mean()
            with np.load(folder/('rare_smoke.npz' if eng else 'rare_8192.npz')) as x:
                a,c=one(m,ev['rare'],w,arm,x,reg,dest,eng)
            rows.extend(a);checks.append(c)
            print(w,arm,'time',round(time.monotonic()-beg,1),'err',c['max_err'],'cross',c['drift'],flush=True)
    df=store(dest,'read',rows);f=store(dest,'restored',checks)
    summary,decision=effects(df,f)
    store(dest,'effects',summary)
    immutable(dest/'decisions.json',decision)
    print(df.groupby(['kind','mode','arm']).rate.mean().unstack().round(5).to_string())
if __name__=='__main__':main(*sys.argv[1:])
