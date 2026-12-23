"""P2. Compare same-source restoration, common receiving state, free closed-loop, A/B/C/D/E."""
from fit import *
from itertools import combinations
def entropy(a):return -(a*a.clamp_min(1e-30).log()).sum(-1)
def sharpen(q,p,target):
    a=score(q,p.k).masked_fill(~p.m8,-torch.inf)
    t=entropy(target)[...,None]
    lo=torch.zeros_like(t);hi=torch.full_like(t,128.)
    for _ in range(23):
        mid=(lo+hi)*.5
        broad=entropy((a*mid).softmax(-1))[...,None]>t
        lo=torch.where(broad,mid,lo);hi=torch.where(broad,hi,mid)
    return (a*((lo+hi)*.5)).softmax(-1)
def pairwise(p,v,d,R,a,dd):
    z={}
    for t in [7,8,9]:
        q=p.q[t]; at=a[t]
        z[f'qnorm{t}']=norm(q)[...,0]
        z[f'H{t}']=entropy(at)
        z[f'mass{t}']=at[...,:128].sum(-1)
        z[f'dnorm{t}']=norm(dd[t])[...,0]
        z[f'gate{t}']=p.n.q_gates[t-1](p.an(t,p.post[t],(p.s6 if t==7 else (p.s if t==8 else p.s+[unit_rms(p.h8)])))).sigmoid().transpose(1,2)
        z[f'gate8write{t}']=norm(p.project(8,p.xn,R[t]))[...,0]
        z[f'Dwrite{t}']=norm(p.project(8,p.xn,R[t])-p.project(8,p.xn,without(R[t],dd[t])))[...,0]
        for u in range(t+1,10):
            k=f'{t}{u}'; au=a[u]
            z['aqcos'+k]=cos(q,p.q[u])
            z['tv'+k]=.5*(at-au).abs().sum(-1)
            z['same'+k]=(at.argmax(-1)==au.argmax(-1)).float()
            gt=at[...,:128];gu=au[...,:128]
            z['hsame'+k]=(gt.argmax(-1)==gu.argmax(-1)).float()
            z['htv'+k]=(gt/gt.sum(-1,True)-gu/gu.sum(-1,True)).abs().sum(-1)*.5
            z['dc'+k]=cos(dd[t],dd[u])
            for name,l,r in [('all',0,256),('F',128,256),('V0',0,128)]:z['rc'+name+k]=cos(R[t][...,l:r],R[u][...,l:r])
            z['wc'+k]=cos(p.project(8,p.xn,R[t]),p.project(8,p.xn,R[u]))
    return z
def without(r,d):return torch.cat([r[...,:128],r[...,128:]-d],-1)
def withD(r,d):return without(r,-d)
def histD(a,d):return read(a[...,:128],d)
def bridge(p,d,salt=0,aux=True):
    a=p.att
    R={7:p.r7,8:p.r8,9:p.r9true}
    dd={t:histD(a[t],d) for t in R}
    anchor=without(R[8],dd[8])
    reads={f'none{t}':without(R[t],dd[t]) for t in R}
    reads.update({f'full{t}':R[t] for t in R})
    features=pairwise(p,p.v,d,R,a,dd)
    alts={'7':dd[7],'9':dd[9],'wrong':histD(a[8],wrong(d)),'noise':rnglike(dd[8],122500+salt)}
    normq=same(p.q[7],p.q[8])
    an=att(normq,p.k,p.m8)
    ae=sharpen(p.q[7],p,a[8])
    alts['norm']=histD(an,d);alts['entropy']=histD(ae,d)
    features['entropy_error']=(entropy(ae)-entropy(a[8])).abs()
    features['qnorm_error']=(norm(normq)-norm(p.q[8])).abs()[...,0]
    # Restore Q7 proportions at Q8 mass and vice versa. Native Q8 recent positions are untouched.
    w7=a[7][...,:128].unflatten(-1,(4,32)); w8=a[8][...,:128].unflatten(-1,(4,32))
    oldwithin=w7/w7.sum(-1,True).clamp_min(1.e-30)*w8.sum(-1,True)
    oldmass=w8/w8.sum(-1,True).clamp_min(1.e-30)*w7.sum(-1,True)
    alts['within7']=histD(oldwithin.flatten(-2),d);alts['mass7']=histD(oldmass.flatten(-2),d)
    keep=features['hsame78'][...,None].bool()
    alts['same7']=torch.where(keep,dd[7],dd[8])
    alts['diff7']=torch.where(keep,dd[8],dd[7])
    for name,D in alts.items():
        reads['fill'+name]=withD(anchor,D)
        reads['match'+name]=withD(anchor,same(D,dd[8]))
    reads['fullnorm']=read(an,p.v)
    reads['fullentropy']=read(ae,p.v)
    reads['reuseV0']=torch.cat((p.r7[...,:128],p.r8[...,128:]),-1)
    reads['reuseF']=torch.cat((p.r8[...,:128],p.r7[...,128:]),-1)
    reads['noV0']=torch.cat((torch.zeros_like(p.r8[...,:128]),p.r8[...,128:]),-1)
    reads['noF']=without(p.r8,p.r8[...,128:])
    heads=torch.tensor([0,1,0,1,1,1,1,1],device='cuda').view(1,8,1,1)
    reads['six']=torch.cat((p.r7[...,:128],torch.where(heads.bool(),p.r8[...,128:],p.r7[...,128:])),dim=-1)
    hs={}
    for group in chunks(reads,8):hs.update(p.swap8(group))
    # Match total contribution in residual stream after all heads, normalization, gate & projection.
    wb=p.project(8,p.xn,anchor);delta=p.ar-wb
    for name in ['7','9','wrong','noise','entropy']:
        u=p.project(8,p.xn,reads['fill'+name])-wb
        wm=same(u,delta)
        h=p.z+wb+wm
        hs['write'+name]=h+p.ffn(8,h,p.s)
        features['wcos'+name]=cos(u,delta)
    hs.update(A=p.h8,B=hs['full7'],C=p.d,D=p.fo,E=p.z)
    hs['X']=p.z+p.ffn(8,p.z,p.s)
    for i in [7,8]:
        write=p.project(7,p.xn7,R[i])
        state=p.z+write;hs['oldgate'+str(i)]=state+p.ffn(8,state,p.s)
    post=p.finish_many(hs,block=7)
    for k in ['A','B','C','D','E','none8']:
        post['clamp'+k]=hs[k]+p.r9
    post.update(direct7=p.z,direct8=p.h8)
    return post,features,hs
def suffices(p,pred,mu):
    post={}
    for i in range(1,4):
        for s in combinations([7,8,9],i):
            name='omit'+''.join(map(str,s))
            post.update(p.swap({name:pred+mu},active=s))
    return post
def observe(p,y,post):
    rival=p.logits(post['E'])
    rival.scatter_(-1,y[...,None],-torch.inf)
    rival=rival.argmax(-1)
    data=dict(target=y,rival=rival)
    for k,h in post.items():
        v=p.logits(h)
        data['ce_'+k]=nll(v,y)
        data['margin_'+k]=v.gather(-1,y[...,None]).squeeze(-1)-v.gather(-1,rival[...,None]).squeeze(-1)
        data['top_'+k]=v.argmax(-1).int()
    return data
def run(case,split):
    n,f=boot(case); m,b=readmaps(case)
    savepath=out/f'{case}_bridge_{split}.npz'
    assert not savepath.exists()
    t=time.time();panels=[]
    data=gpu(getdata(split))
    for j,x in enumerate(data.split(int(os.environ.get('BRIDGE_B','32')))):
        p,y=panel(n,f,x,j==0)
        v,pr,mu,d=decompose(p,m)
        post,features,hs=bridge(p,d,salt=j)
        post.update(suffices(p,pr,mu))
        post['ref']=p.h9
        z=observe(p,y,post)
        # attention and norms kept per query head per article
        z.update({'g_'+k:h.mean(-1) for k,h in features.items()})
        panels.append(npdict(z))
        if j%4==0:print(case,split,j,peak(),round(time.time()-t,2),flush=True)
    allv=merge(savepath,panels)
    print('DONE',round(time.time()-t,2),len(data),flush=True)
    assert np.array_equal(allv['target'],data[:,-32:].cpu().numpy())
    for name in ['A','full8','clampA']:
        assert np.abs(allv['ce_'+name]-allv['ce_ref']).mean()<.001
    assert np.mean(allv['g_entropy_error'])<.001
    prev=out/f'{case}_store_{split}.npz'
    if prev.exists():
        z0=np.load(prev)
        assert np.array_equal(z0['target'],allv['target'])
        print('matching P1',np.mean(np.abs(z0['ce_block']-allv['ce_omit789'])))
        assert np.mean(np.abs(z0['ce_block']-allv['ce_omit789']))<.001
if __name__=='__main__':
    with torch.no_grad():run(*sys.argv[1:3])
