"""The readout interaction equals a question main shift times a clue contrast plus a joint shift times average content."""
from cross16 import *
from joint16 import replace
from structure16 import decode_init,cached
def groups(ns):
    return [''.join(k for k,j in zip(ns,v) if j) or 'z' for v in product([0,1],repeat=len(ns))]
def sets(n,f,tag,bs=64):
    mode,v=tag.split('_')
    meta=load(mode,int(v))
    for k in range(0,len(meta),bs):
        data=meta[k:k+bs]
        x=gpu([q['ids'] for q in data]);y=gpu([q['labels'] for q in data])
        p=Matrix(n,f,x,gpu([[136]]*len(x)),k==0)
        yield k,p,y,gpu([q['order'] for q in data])
def qshift(d):
    a,b,c,e=grid(d)
    return ((a-b)+(c-e))*.25
def fitmean(n,f,case):
    path=out/f'{case}_qshift.pt'
    if path.exists():return torch.load(path,weights_only=True,map_location='cuda')
    pairs=[];ids=[]
    for j,p,y,ord in sets(n,f,'action_0'):
        pairs.append(qshift(p.att[8]-p.att[7])[::2]);ids.append(ord[::2])
    a=torch.cat(pairs);r=torch.cat(ids)
    avg=torch.stack([a[r==i].mean(0) for i in [0,1]])
    torch.save(avg,path)
    return avg
def pad(x):
    z=torch.zeros_like(x)
    return torch.cat([z,x],-1)
def rel(x):return x/x.sum(-1,True).clamp_min(1e-30)
def batch(p,y,order,avg,seed,bases_):
    ar=p.att[8];ao=p.att[7];dv=ar-ao;n=len(p.z)
    iu=torch.arange(n,device=p.z.device)
    fact=iu^8;oth=iu^1
    loc=torch.arange(p.k.size(2),device=p.z.device)[None,None,None,:]-(106+11*order[:,None,None,None])
    take=(loc>=0)&(loc<11)
    b=dv*take;pivot=qshift(b);joint=J(b)
    assert (p.v[:,:,:128]-p.v[oth,:,:128]).abs().max()<1.e-6
    # sign already in qshift at question flip and in Vdiff at occupation flip
    diff=(p.v-p.v[fact])*.5
    av=(p.v+p.v[fact])*.5
    base=read(pivot,diff);sel=read(joint,av)
    Jall=J(read(b,p.v))
    assert (base+sel-Jall).abs().max()<5e-6
    left=p.r8-Jall
    dct=dict(real=p.r8,base=left,first=left+base,second=left+sel,restored=left+base+sel,
             rand=left+same(J(rnglike(base,seed)),base))
    # Fixed common direction diagnostic. Current phrase and specific occupations are excluded from fitted b_q.
    sign=(1-2*(iu%2))[:,None,None,None]
    for label,idx in [('bank',order),('other',order^1)]:
        new=avg[idx]*sign*take
        b_=read(new,diff)
        dct[label]=left+b_
        dct[label+'Eq']=left+same(b_,base)
        if label=='bank':
            j=(106+11*order)[:,None]+torch.arange(11,device=p.z.device)[None]
            index=j[:,None,None,:].expand(-1,8,1,-1)
            w=new.gather(-1,index)
            wrong=new.scatter(-1,index,w.roll(5,-1))
            dct['roll']=left+read(wrong,diff)
            dct['rollEq']=left+same(read(wrong,diff),base)
    for ref,a in [('o',ao),('n',ar)]:
        u=rel(sum(grid(a))*take)
        flat=pivot.sum(-1,True)*u
        parts={'M':read(flat,diff),'W':read(pivot-flat,diff),'S':sel}
        for pattern in groups('MWS'):dct[ref+pattern]=left+sum(x for k,x in parts.items() if k in pattern)
    vals={}
    v0=p.v0
    vals['O']=torch.cat([v0,torch.zeros_like(v0)],-1)
    vals['A']=pad(p.slot[7][...,0:1]*v0)
    vals['V']=pad(p.slot[7][...,4:5]*p.raw[7])
    vals['M']=p.v-vals['O']-vals['A']-vals['V']
    terms={k:read(pivot,(w-w[fact])*.5) for k,w in vals.items()}
    for pattern in groups('OAMV'):dct['f'+pattern]=left+sum(x for k,x in terms.items() if k in pattern)
    assert abs(dct['fOAMV']-dct['first']).max()<5e-6
    # Swap only total mass or only within-span proportions. Complement conditional distribution fixed to A8.
    ao1=(ao*take).sum(-1,True)
    ar1=(ar*take).sum(-1,True)
    for key,a,m in [('amount',ar,ao1),('within',ao,ar1),('both',ao,ao1)]:
        w=m*rel(a*take)+(1-m)*rel(ar*(~take))
        assert (w.sum(-1)-1).abs().max()<1.e-4 and (w>=0).all()
        dct[key]=read(w,p.v)
    # Matched magnitude after the actual writing nonlinearity for both factors.
    wb=p.project(8,p.xn,left)
    wb1=p.project(8,p.xn,dct['first'])-wb
    hs={}
    for key in ['first','second','bank','other','roll','rand']:
        vec=p.project(8,p.xn,dct[key])-wb
        h=p.z+wb+same(vec,wb1)
        hs['weq'+key]=h+p.ffn(8,h,p.s)
    for items in chunks(dct,6):hs.update(p.swap8(items))
    final=p.finish_many(hs,block=7)
    # Repeat the same factor with reconstructed F in the whole trajectory.
    v=cached(p,bases_)['pred']
    r=replace(p,p.k[:,:,:128],v)
    att8=att(r.q[8],r.k,r.m8)
    d=(att8-ao)*take
    Jnew=J(read(d,r.v))
    first=read(qshift(d),(r.v-r.v[fact])*.5)
    sol=r.swap8(dict(sbase=r.r8-Jnew,sfirst=r.r8-Jnew+first,ssecond=r.r8-first))
    final.update(r.finish_many(sol));final['sreal']=r.h9
    z={'out_'+k:select(p,h,y) for k,h in final.items()}
    for key,v in [('base',base),('sel',sel),('joint',Jall)]:
        z['norm_'+key]=norm(v).squeeze(-1).squeeze(-1)
    z['pivot']=pivot[:,:,0];z['joint']=joint[:,:,0];z['att7']=ao[:,:,0];z['att8']=ar[:,:,0]
    return npdict(z)
def run(n,f,case,tag,avg,bs):
    dest=out/f'{case}_product_{tag}.npz'
    if dest.exists():return
    a=[]
    for k,p,y,order in sets(n,f,tag):
        a.append(batch(p,y,order,avg,123650+k,bs))
        if k%384==0:print(case,tag,k,peak(),flush=True)
    z=merge(dest,a)
    ref=np.load(out/f'{case}_cross_{tag}.npz')
    for q,w in [('real','A'),('restored','A'),('base','slotjob')]:
        assert abs(ref['out_'+w][:,:8]-z['out_'+q][:,:8]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        m=fitmean(n,f,case)
        bs={t:decode_init(n,t) for t in (4,7)}
        for s in sys.argv[2:]:run(n,f,case,s,m,bs)

