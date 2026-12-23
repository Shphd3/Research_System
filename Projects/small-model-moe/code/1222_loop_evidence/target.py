"""Retrospective exact repetition. Selection uses the target, solely for offline intervention."""
from bridge import *
import re
def filter_words(split):
    dat=np.load(out/(split+'.npz'));ids=dat['ids'];N=len(ids)
    y=ids[:,-32:];inds=np.arange(32)[None,:]+129
    good=np.zeros(int(ids.max())+1,bool);letter=np.zeros_like(good)
    for token in np.unique(ids):
        q=tok.decode([int(token)])
        good[token]=bool(re.fullmatch(' [A-Za-z]{3,}',q))
        letter[token]=bool(re.match('[A-Za-z]',q))
    hits=ids[:,None,:]==y[:,:,None]
    i=hits[:,:,:128].argmax(-1)
    keep=(hits[:,:,:128].sum(-1)==1)&((hits[:,:,128:]&(np.arange(128,161)<inds[...,None])).sum(-1)==0)&good[y]
    # Nested stricter boundary check. A following subword is not necessarily a word boundary.
    full=keep&(~letter[ids[np.arange(N)[:,None],i+1]])
    full[:,:31]&=~letter[ids[:,130:]]
    full[:,31]=False
    return keep,full,i
def slot(a,b,pos,p):
    index=pos[:,None,:,None].expand(-1,8,-1,1)
    ma=a.gather(-1,index);mb=b.gather(-1,index)
    other=1-ma
    conditional=a.scatter(-1,index,0.)
    normed=conditional/conditional.sum(-1,True).clamp_min(1e-37)
    assert (normed.sum(-1)-1).abs().max()<1.e-4
    modified=normed*(1-mb)
    d=modified.scatter(-1,index,mb)
    assert (d.sum(-1)-1).abs().max()<1.e-4 and (d.masked_select(~p.m8)==0).all()
    return d,ma,mb
def gather(x,i):return rep(x).gather(2,i[:,None,:,None].expand(-1,8,-1,x.size(-1)))
def target_batch(p,y,i,pr,d,salt):
    a,b=p.att[8],p.att[7]
    j=i^16
    old,am,bm=slot(a,b,i,p)
    faux,cm,dm=slot(a,b,j,p)
    new,_,_=slot(b,a,i,p)
    reads={'use7mass':read(old,p.v),'shift':read(faux,p.v),'add8mass':read(new,p.v)}
    dA=am-bm
    jnew=old.gather(-1,j[:,None,:,None].expand(-1,8,-1,1))
    dv=gather(p.v,j)-gather(p.v,i)
    reads['swap']=p.r8+(am-cm)*dv
    reads['swap7mass']=reads['use7mass']+(bm-jnew)*dv
    reads['withinD']=p.r8+(am-cm)*torch.cat([torch.zeros_like(dv[...,:128]),gather(d,j)-gather(d,i)],-1)
    for key,delta in [('v0',dv[...,:128]),('F',dv[...,128:])]:
        u=torch.zeros_like(delta)
        reads['swap'+key]=p.r8+(am-cm)*torch.cat([delta if key=='v0' else u,delta if key=='F' else u],-1)
    if p.n.arm!='latest':
        for t,m in [('7',4),('0',0)]:
            actual=p.raw[int(t)]*p.slot[7][...,m:m+1]
            diff=gather(actual,j)-gather(actual,i)
            reads['swapF'+t]=p.r8+(am-cm)*torch.cat([torch.zeros_like(diff),diff],-1)
    for t in range(8):
        reads['head'+str(t)]=p.r8.clone()
        reads['head'+str(t)][:,t]=reads['use7mass'][:,t]
    base={}; 
    for subs in chunks(reads,7):base.update(p.swap8(subs))
    move=p.project(8,p.xn,reads['use7mass'])-p.ar
    sham=p.project(8,p.xn,reads['shift'])-p.ar
    for key,r in [('shiftEq',sham),('random',rnglike(move,105324+salt)),('reverse',-move)]:
        h=p.d+same(r,move)
        base[key]=h+p.ffn(8,h,p.s)
    post=p.finish_many(base);post['A']=p.h9;post['E']=p.finish(p.z)
    post['B']=p.finish(p.fo+p.ffn(8,p.fo,p.s));post['C']=p.finish(p.d);post['D']=p.finish(p.fo)
    post['direct7']=p.z;post['direct8']=p.h8
    z=observe(p,y,post)
    for k,h in post.items():
        w=p.logits(h)
        z['rank_'+k]=(w>w.gather(-1,y[...,None])).sum(-1).int()+1
    for key,vec in [('a8',am),('a7',bm),('s8',cm),('s7',dm)]:
        z[key]=vec[...,0].transpose(1,2)
    z.update(dnorm=norm(move)[...,0],shamnorm=norm(sham)[...,0],dot=cos(sham,move))
    return z
def run(n,f,m,case,split):
    file=out/f'{case}_repeat_{split}.npz'
    if file.exists():return
    keep,strict,where=filter_words(split)
    data=gpu(getdata(split))
    print('panel',case,split,keep.sum(),strict.sum(),keep.any(-1).sum(),flush=True)
    parts=[];bs=24
    for k,x in enumerate(data.split(bs)):
        p,y=panel(n,f,x,k==0)
        v,pr,mu,d=decompose(p,m)
        sl=slice(k*bs,k*bs+len(x));i=gpu(where[sl])
        z=npdict(target_batch(p,y,i,pr,d,k))
        ii,jj=np.where(keep[sl])
        items={key:a[ii,jj] for key,a in z.items()}
        items.update(row=ii+k*bs,j=jj,slot=where[sl][ii,jj],strict=strict[sl][ii,jj])
        parts.append(items)
        if k%16==0:print('batch',k,peak(),flush=True)
    z=merge(file,parts)
    ref=np.load(out/f'{case}_bridge_{split}.npz')
    a=(z['row'],z['j'])
    for key in 'ABCDE':
        assert abs(z['ce_'+key]-ref['ce_'+key][a]).mean()<.001
    assert np.array_equal(z['target'],ref['target'][a])
    print('DONE',case,split,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case);m,b=readmaps(case)
        for tag in sys.argv[2:]:run(n,f,m,case,tag)

