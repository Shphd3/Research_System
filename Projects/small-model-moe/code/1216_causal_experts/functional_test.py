"""Do two expert readouts win on opposite sides of the same-token comparison?"""
import sys
from util import ROOT, HERE, sha, json, np, shutil, save, seal
import torch
from confirm import restore
from relative_gate import pairs
from real_results import verify, previous, dump

def choose(dom,p):
    """p is an involution. Count one observation per unordered pair."""
    a,b=dom.ravel().astype("int64"),dom.ravel()[p.ravel()].astype("int64")
    n=int(dom.max()+1)
    count=np.bincount((a*n+b)[a<b].astype('int64'),minlength=n*n).reshape(n,n)
    if count.max()==0:return dict(a=0,b=1,n=0)
    i,j=np.unravel_index(count.argmax(),count.shape)
    return dict(a=int(i),b=int(j),n=int(count[i,j]))

def relevant(dom,swap,selected):
    a,b=selected['a'],selected['b']
    rhs=dom.ravel()[swap]
    left=(dom==a)&(rhs==b)
    right=(dom==b)&(rhs==a)
    assert left.sum()==right.sum() and np.all(right.ravel()[swap[left]])
    return left|right

@torch.inference_mode()
def discovery(m,docs):
    offset=int(not hasattr(m,'study_u'))
    x=torch.as_tensor(docs[:,:-1],device='cuda',dtype=torch.long)
    with torch.autocast('cuda',torch.bfloat16):
        z=torch.cat([m.traces(b)[2]['r'][...,offset:].argmax(-1) for b in x.split(32)])
    dom=z.cpu().numpy()
    return choose(dom,pairs(docs,dom,m.vocab,same_y=True))

def directions(m,info,sel,heads):
    """Compute the native and two forced directions in FP32. No saved [T,E,V] tensor."""
    u=info['u'][sel]
    r=info['r'][sel]
    skip=not hasattr(m,'study_u')
    start=int(skip)
    force=[r]
    for k in heads:
        f=torch.zeros_like(r)
        f[:,:start]=r[:,:start]
        f[:,k+start]=r[:,start:].sum(-1)
        torch.testing.assert_close(f.sum(-1),r.sum(-1))
        force.append(f)
    def read(rr):
        if not skip:
            h=(u.unflatten(-1,(m.study_experts,m.study_group_dim))*rr[...,None]).flatten(-2)
            return h@m.study_u.T
        return m.revise(u.new_zeros((len(u),m.vocab)),u,rr)
    native,aa,bb=map(read,force)
    def length(z):return z.std(-1,correction=0,keepdim=True)
    norm=length(native)
    def adjust(z):
        zscale=length(z)
        assert (zscale>0).all()
        aligned=z*(norm/zscale)
        torch.testing.assert_close(length(aligned),norm,rtol=3.e-5,atol=2.e-7)
        return aligned
    return [native,aa,bb,adjust(aa),adjust(bb)]

@torch.inference_mode()
def effects(m,docs,dom,take,ab):
    """Keep the deployed address and its mass unchanged. Use a raw-score residual."""
    data=torch.tensor(docs,dtype=torch.long,device='cuda')
    mask=torch.tensor(take,dtype=torch.bool,device='cuda')
    preferred=torch.tensor(dom.astype('int64'),device='cuda')
    offset=int(not hasattr(m,'study_u'))
    out=[]
    for row,keep,tops in zip(data.split(32),mask.split(32),preferred.split(32)):
        if not keep.any():continue
        x,y=row[:,:-1],row[:,1:]
        z=[]
        hook=m.lm_head.register_forward_hook(lambda layer,args,v:z.append(v[keep].float()))
        try:
            with torch.autocast('cuda',torch.bfloat16):public,rev,info=m.traces(x)
        finally:hook.remove()
        assert len(z)==1
        r=info['r'][keep]
        assert torch.equal(r[:,offset:].argmax(-1),tops[keep])
        lp,gate,a=public
        label=y[keep]
        corr=directions(m,info,keep,[ab['a'],ab['b']])
        if gate is not None:
            match=x[:,None,None,:]==y[:,None,:,None]
            p_mem=(a*match).sum(-1).transpose(1,2)[keep]
            mem=(p_mem*gate[keep][:,1:]).sum(-1)
            p_word=gate[keep][:,0]
        else:
            mem=torch.zeros(len(label),device=x.device);p_word=torch.ones_like(mem)
        def loss(score):
            token=score.log_softmax(-1).gather(1,label[:,None])[:,0]
            return -torch.logaddexp(token+p_word.log(),mem.log())
        check=loss(rev[0][keep])
        torch.testing.assert_close(check,-m.target(rev,x,y)[keep],rtol=1.e-5,atol=1.e-5)
        out.append(torch.stack([check]+[loss(z[0]+delta) for delta in corr],1))
    return torch.cat(out).cpu().numpy() if out else np.empty((0,6),dtype='float32')

def summarize(records,weights,ndocs,ab,arm,name):
    rows=[]
    for side,head in zip(['a','b'],[ab['a'],ab['b']]):
        idx=records['dom']==head
        for group,mask in [('all',idx),('tail',idx&records['tail']),('both_first_tail',idx&records['both_first']&records['tail'])]:
            n=int(mask.sum())
            docs=records['doc'][mask]
            den=np.bincount(docs,minlength=ndocs)
            counts=weights@den
            for treatment in ('mass','std'):
                inside=records['loss'][mask].astype('float64')
                i=2+(0 if treatment=='mass' else 2)
                j=i+1
                if side=='b':i,j=j,i
                out=dict(model=name,arm=arm,side=side,head=head+1,other=(ab['b'] if side=='a' else ab['a'])+1,
                    dev_pairs=ab['n'],subset=group,treatment=treatment,n=n,docs=int((den>0).sum()),
                    eligible=int(n>=100 and (den>0).sum()>=50 and ab['n']>0))
                d=inside[:,j]-inside[:,i]
                if n:
                    diff=np.bincount(docs,weights=d,minlength=ndocs)
                    draws=(weights@diff)[counts>0]/counts[counts>0]
                    lo,hi=map(float,np.quantile(draws,[.025,.975]))
                    out.update(native=float(inside[:,0].mean()),own=float(inside[:,i].mean()),other_nll=float(inside[:,j].mean()),
                            delta=float(d.mean()),lo=lo,hi=hi,mae=float(np.abs(inside[:,0]-inside[:,1]).mean()))
                else:out.update(native=None,own=None,other_nll=None,delta=None,lo=None,hi=None,mae=None)
                rows.append(out)
    return rows

def main(stage,arms):
    home=ROOT/'remote'/stage
    spec=json.load(open(home/'release'/(stage+'.json')))
    train=home/'results/train'
    trainset=ROOT/spec.get('data','text')
    d=ROOT/spec.get('eval_source',trainset.name)
    prior=ROOT/(stage+'_relative')
    for p in dict.fromkeys([trainset,d,prior]):verify(p)
    out=ROOT/(stage+'_functions');out.mkdir()
    shutil.copy(HERE/'functional_test.py',out)
    shutil.copy(HERE/'relative_gate.py',out)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    dev=np.load(trainset/'dev.npy')
    selected={}
    for a in arms:
        for seed in spec['seeds']:
            name=f's{seed}_{a}'
            selected[name]=discovery(restore(train/name),dev)
            print('DEV',name,selected[name],flush=True)
    save(out/'choices.json',selected)
    docs=np.load(d/'eval.npy')
    group=np.load(trainset/'groups.npy')
    seen=previous(docs,len(group))
    n=len(docs)
    weights=np.random.default_rng(151735).multinomial(n,np.ones(n)/n,size=2000).astype('float64')
    rows=[]
    torch.backends.cuda.matmul.allow_tf32=False
    for name,ab in selected.items():
        a=name.split('_',1)[1]
        z=np.load(prior/(name+'.npz'))
        dom,swap=z['dom'],z['matched_y_permutation']
        keep=relevant(dom,swap,ab)
        i,t=np.nonzero(keep)
        alt=swap[keep]
        target=docs[i,t+1]
        assert np.all(target==docs[:,1:].ravel()[alt]) and np.all(docs[i,t]==docs[:,:-1].ravel()[alt])
        assert np.all(i!=alt//keep.shape[1])
        model=restore(train/name)
        torch.backends.cuda.matmul.allow_tf32=True
        # The stored gates were collected in BF16 with the same TF32 policy.
        l=effects(model,docs,dom,keep,ab)
        assert len(l)==len(t) and np.isfinite(l).all()
        del model
        rec=dict(doc=i,position=t,partner=alt,dom=dom[keep],target=target,x=docs[i,t],
                 tail=group[target]>=2,both_first=~(seen[keep]|seen.ravel()[alt]),loss=l)
        np.savez(out/(name+'.npz'),**rec)
        current=summarize(rec,weights,n,ab,a,name)
        print(name,'Δ(other−own)',[(r['n'],r['delta']) for r in current if r['subset']=='all'],flush=True)
        rows.extend(current)
    dump(out/'summary.csv',rows)
    seal(out,dict(source=sha(prior/'manifest.json'),arms=arms,stage=stage,cols=['native','recomputed','a','b','a_std','b_std'],
         note='DEV selects the largest matched expert pair. Positive delta favors local use of its own dominant expert.'))
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
