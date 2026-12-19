"""Held-out matched coactivation and log-probability effects of document-code edits."""
from sae_real import *
from real_results import previous
import collections

def keys(window,vocab):
    assert window.ndim==2
    span=window.shape[1]
    return (window.astype(np.int64)+vocab*np.floor(np.log2(np.arange(1,span+1))).astype(np.int64)).reshape(-1)

def conditional(g,c,p,span):
    """Expected P(parent | child) by independently matching x, length bin, other document."""
    indices=np.flatnonzero(c)
    assert len(c)==len(g)==len(p)
    totals=np.bincount(g)
    hits=np.bincount(g,weights=p)
    ix=indices if len(indices)>0 else np.zeros(0,int)
    size=ix//span
    group=g[ix]
    other=(g.reshape(-1,span)[size]==group[:,None])
    denom=totals[group]-other.sum(1)
    num=hits[group]-(p.reshape(-1,span)[size]&other).sum(1)
    ok=denom>0
    return dict(eligible=int(ok.sum()),covered=float(ok.mean()) if len(ok) else None,
                observed=float(p[ix[ok]].mean()) if ok.any() else None,
                conditional_null=float((num[ok]/denom[ok]).mean()) if ok.any() else None)

def matched(g,c,p,span,seed,limit=2048):
    rng=np.random.default_rng(seed)
    pools=collections.defaultdict(list)
    for ix in rng.permutation(np.flatnonzero(p&~c)):
        pools[g[ix]].append(ix)
    used=set();out=[]
    for ix in rng.permutation(np.flatnonzero(p&c)):
        if ix//span in used:continue
        pool=pools[g[ix]]
        tmp=[]
        while pool:
            j=pool.pop()
            if j//span in used:continue
            if j//span==ix//span:
                tmp.append(j)
                continue
            out.append((ix,j))
            used.update((j//span,ix//span))
            break
        pool.extend(tmp)
        if len(out)==limit:break
    assert len(used)==2*len(out)
    return np.asarray(out,dtype=int).reshape(-1,2)

@torch.no_grad()
def coding(a,x):
    idx=[];val=[]
    for batch in x.split(8192):
        i,v=a.encode(batch)
        idx.append(i.int());val.append(v)
    return torch.cat(idx),torch.cat(val)

def plan(a,x,chosen,g,span,seed,case):
    i,v=coding(a,x)
    needed=sorted(set(q[k] for q in chosen for k in ('child','parent')))
    masks={}
    for k in needed:masks[k]=((i==k)&(v>0)).any(-1).cpu().numpy()
    tables=[];rows=[]
    for j,q in enumerate(chosen):
        c,p=q['child'],q['parent']
        left,right=masks[c],masks[p]
        group=matched(g,left,right,span,seed+3218+j)
        score=conditional(g,left,right,span)
        keep=left&right
        tables.append(dict(case=case,rank=j,child=c,parent=p,dev=q['conditional'],dev_gap=q['gain'],
             strict_dev=q['strict'],parent_rate=right.mean(),child_rate=left.mean(),
             child_positions=int(left.sum()),joint_positions=int(keep.sum()),joint_docs=int(keep.reshape(-1,span).any(1).sum()),
             matched=len(group),**score))
        if len(group):
            assert np.all(g[group[:,0]]==g[group[:,1]])
            rows.append(np.column_stack([group]+[np.full(len(group),k) for k in (j,c,p)]))
    assert rows
    match=np.concatenate(rows,axis=0)
    return tables,match,i,v

def change(lp,posterior,y,delta,U):
    """Return new minus original mixed NLL. Preserve the original local reconstruction error."""
    # Shift the exact stored vocabulary log-probs in FP32, not the copy route.
    shifted=lp+delta@U.T
    log_ratio=(shifted.log_softmax(-1)-lp).gather(1,y[:,None]).squeeze(1).double()
    posterior=posterior.double()
    return -torch.logaddexp(torch.log1p(-posterior),posterior.log()+log_ratio)

def directions(a,index,mag,match,seed):
    # Each row contains positions for both-active and parent-only observations.
    l,r,_,c,p=torch.as_tensor(match,device=index.device).T
    def term(pos,code):
        val=mag[pos].masked_fill(index[pos]!=code[:,None],0.).sum(-1)
        assert val.min()>0
        return a.decoder[code]*val[:,None],val
    child,vc=term(l,c)
    parent,vp=term(l,p)
    parent2,vq=term(r,p)
    gen=torch.Generator(device=index.device).manual_seed(seed)
    def control(pos):
        valid=(index[pos]!=p[:,None])&(index[pos]!=c[:,None])&(mag[pos]>0)
        assert valid.any(-1).all()
        rx=torch.rand(valid.shape,device=index.device,generator=gen).masked_fill(~valid,-1)
        ids=index[pos,rx.argmax(1)]
        return a.decoder[ids.long()]
    ref=control(l);ref2=control(r)
    def same(t,v):
        return t*(v.norm(dim=-1,keepdim=True)/t.norm(dim=-1,keepdim=True).clamp_min(1.e-8))
    # Insert only the child's contribution, preserving every other component.
    return {'drop_child':-child,'control_child':-same(ref,child),
            'drop_parent':-parent,'control_parent':-same(ref,parent)},{
            'add_child':child,'add_control':same(ref2,child),
            'drop_parent':-parent2,'control_parent':-same(ref2,parent2)}

@torch.no_grad()
def evaluate(m,rows,designs):
    dev=m.study_u.device
    span=rows.shape[1]-1
    for d in designs:
        d['effect']={}
        for b in range(2):
            idx=d['match'][:,b]
            order=np.argsort(idx)
            for key,vec in d['edits'][b].items():
                d['effect'][f'{b}_{key}']=np.full(len(idx),np.nan)
            d.setdefault('order',[]).append((order,idx[order]))
    for start in range(0,len(rows),32):
        dat=torch.as_tensor(rows[start:start+32].astype(np.int64),device=dev)
        x=dat[:,:-1];y=dat[:,1:]
        with torch.autocast('cuda',torch.bfloat16):
            _,pred,info=m.traces(x)
            logp,post,_=m.target(pred,x,y,details=True)
        for d in designs:
            for b,(order,ids) in enumerate(d['order']):
                lo,hi=ids.searchsorted([start*span,(start+len(dat))*span])
                if hi==lo:continue
                pick=order[lo:hi]
                kk=torch.as_tensor(ids[lo:hi]-start*span,device=dev)
                lp=pred[0].flatten(0,1)[kk]
                prob=post[:,:,0].reshape(-1)[kk]
                truth=y.reshape(-1)[kk]
                gain=info['r'].flatten(0,1)[kk].repeat_interleave(m.study_group_dim,1)
                for key,vec in d['edits'][b].items():
                    shift=change(lp,prob,truth,vec[pick]*gain,m.study_u)
                    d['effect'][f'{b}_{key}'][pick]=shift.cpu().numpy()
        del pred,info,post,logp

def report(d,out):
    case=d['case'];q=d['match'];cat=d['category']
    assert all(np.isfinite(v).all() for v in d['effect'].values())
    np.savez(out/(case+'.npz'),pairs=q,first=cat,**d['effect'])
    effects=[]
    for j in [-1]+np.unique(q[:,2]).tolist():
        m=q[:,2]==j if j!=-1 else q[:,2]>=0
        for b in [0,1]:
            for family,ok in [('all',m),('first',m & cat[:,b])]:
                if not ok.any():continue
                r=dict(case=case,rank=j,side='both' if b==0 else 'parent',subset=family,n=int(ok.sum()),
                       docs=len(np.unique(q[ok,b]//256)))
                for k,v in d['effect'].items():
                    if k.startswith(str(b)+'_'):r[k[2:]]=v[ok].mean()
                effects.append(r)
    return effects

def main(src,tag):
    source=ROOT/src;out=ROOT/tag
    verify(source)
    out.mkdir()
    for file in ('sae_real.py','sae_nesting.py'):shutil.copy(HERE/file,out)
    data=ROOT/'corpus_second'
    text=ROOT/'text'
    verify(data);verify(text)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    rows=np.load(data/'eval.npy')
    groups=np.load(text/'groups.npy')
    span=rows.shape[1]-1
    assert span==256 and len(rows)==8192
    g=keys(rows[:,:-1],len(groups))
    first=((groups[rows[:,1:]]>=2)&~previous(rows,len(groups))).reshape(-1)
    assert int(first.sum())==334400
    tables=[];effects=[];fits=[]
    for lm in SEEDS:
        path=BASE/f's{lm}_{ARM}'
        m=restore(path)
        x=capture(m,rows)
        plans=[]
        for s in SAES:
            case=f'l{lm}s{s}'
            folder=source/case
            a=load_one(folder)
            status,_,_=check(a,x)
            fits.append(dict(case=case,**status))
            chosen=json.load(open(folder/'selection.json'))[:16]
            t,q,i,v=plan(a,x,chosen,g,span,lm*13+s,case)
            tables.extend(t)
            dirs=directions(a,i,v,q,lm*41+s)
            cat=first[q[:,:2]]
            plans.append(dict(case=case,match=q,edits=dirs,category=cat))
            print(case,len(q),np.mean([r['observed'] for r in t]),np.mean([r['conditional_null'] for r in t]),flush=True)
            del i,v,a
        del x
        evaluate(m,rows,plans)
        for plan_ in plans:
            scores=report(plan_,out)
            effects.extend(scores)
            print(scores[:1],flush=True)
        del m,plans
    dump(out/'fit.csv',fits);dump(out/'association.csv',tables)
    dump(out/'interventions.csv',effects)
    seal(out,dict(source=sha(source/'manifest.json'),eval=sha(data/'manifest.json'),
        control='same latent norm on another active direction, excluding both designated features',
        unit='position, no repeated documents within one feature pair; documents repeat between pairs'))
if __name__=='__main__':main(sys.argv[1],sys.argv[2])

