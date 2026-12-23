"""Factorial clue x question effect at the answer position. Diagnostic donor interventions only."""
from bridge import *
from tasks import load
from qualify import select
from itertools import product
PARTS='XOUF'
combs=[''.join(k for k,j in zip(PARTS,v) if j) or 'z' for v in product([0,1],repeat=4)]
def grid(x):
    i=torch.arange(len(x),device=x.device)
    return x,x[i^1],x[i^8],x[i^9]
def J(x):
    u,v,w,z=grid(x)
    return ((u-v)-(w-z))*.25
def bases(x):
    u,v,w,z=grid(x)
    return [(u+v+w+z)*.25,(u+v-w-z)*.25,(u-v+w-z)*.25]
def perpend(x,old,delta):
    """One orthogonal basis per matched 2x2. Repeated vector for the group with signs +/-."""
    i=torch.arange(len(x),device=x.device)
    start=i[(i&9)==0]
    mat=torch.cat([z[start] for z in (*grid(x),*grid(old),*bases(delta))],1).double()
    v=J(delta)[start].double()
    U,s,Vt=torch.linalg.svd(mat,full_matrices=False)
    assert s[:,-1].min()>1e-7
    lead=(v@Vt.transpose(1,2))@Vt
    left=v-lead
    check=(left@mat.transpose(1,2)).abs().max()
    assert check<1.e-7
    def broadcast(z):
        a=torch.empty_like(x)
        for j in (0,1,8,9):a[start^j]=z.float()*(1 if j in (0,9) else -1)
        return a
    return broadcast(left),broadcast(lead)
def x7trial(p,z):
    src=p.s6+[unit_rms(z)]
    xn=p.an(8,z,src)
    r=native_sdpa(p.project_q(8,xn),p.k,p.v,p.m8)
    h=z+p.project(8,xn,r)
    h=h+p.ffn(8,h,src)
    src=src+[unit_rms(h)]
    xn=p.an(9,h,src);r=native_sdpa(p.project_q(9,xn),p.k,p.v,p.m9)
    h=h+p.project(9,xn,r)
    return h+p.ffn(9,h,src)
def semantic_batch(p,y,slot,seed):
    b=len(p.z);it=torch.arange(b,device=p.z.device)
    assert b%32==0
    post=dict(A=p.h9,E=p.finish(p.z),C=p.finish(p.d),D=p.finish(p.fo))
    hs={'B':p.fo+p.ffn(8,p.fo,p.s)}
    def write(u):
        v=p.fo+u
        return v+p.ffn(8,v,p.s)
    u=p.ar-p.ao
    j=J(u);perp,para=perpend(p.z,p.ao,u)
    assert (perp+para-j).abs().max()<1e-5 and J(u-j).abs().max()<1e-5
    z=dict(normJ=norm(j)[:,0,0],normPerp=norm(perp)[:,0,0],normU=norm(u)[:,0,0],
           normX7=norm(J(p.z))[:,0,0],normAtt=norm(J(p.ar))[:,0,0],
           normE=norm(J(p.moe))[:,0,0],normX8=norm(J(p.h8))[:,0,0])
    for key,d in [('J',j),('perp',perp),('para',para)]:
        hs['no'+key]=write(u-d)
        hs['same'+key]=write(same(u-d,u))
        hs['flip'+key]=write(u-2*d)
        if key!='para':
            for r in range(4):
                noise=J(rnglike(u,seed+74729+r))
                hs['rand'+key+str(r)]=write(u-same(noise,d))
    # Remove interaction in the read itself, upstream of the current gates.
    readcases={'pre':p.r8-J(p.r8-p.r7),'curr':p.r8-J(p.r8)}
    for t in (7,8):
        for kind,s in [('phrase',2),('other',1)]:
            q=p.q[t][it^s]
            readcases[f'q{t}'+kind]=native_sdpa(q,p.k,p.v,p.m8)
            readcases[f'nq{t}'+kind]=read(att(same(q,p.q[t]),p.k,p.m8),p.v)
            readcases[f'hq{t}'+kind]=read(sharpen(q,p,p.att[t]),p.v)
    # Slot is the occupational evidence for both question variants.
    order=slot
    where=torch.arange(p.k.size(2),device=p.x.device)[None,:]
    who=(where>=order[:,None])&(where<order[:,None]+11)
    cond=dict(job=who,animal=(where>=106)&(where<128)&~who,history=where<106,suffix=where>=128)
    diff=p.att[8]-p.att[7]
    acc=0
    for k,mask in cond.items():
        vec=read(diff*mask[:,None,None,:],p.v)
        acc=acc+vec
        readcases['slot'+k]=p.r8-J(vec)
        readcases['omit'+k]=p.r8-vec
        for t in (7,8,9):z['mass'+str(t)+k]=(p.att[t]*mask[:,None,None,:]).sum(-1).squeeze(-1)
    assert abs(acc-p.r8+p.r7).mean()<1e-5
    for g in chunks(readcases,6):hs.update(p.swap8(g))
    hs.update(x8=p.h8-J(p.h8),x8a=p.h8-J(p.ar),x8f=p.h8-J(p.moe))
    parts=dict(X=J(p.z),O=J(p.ao),U=j,F=J(p.moe))
    for comb in combs:
        hs['j'+comb]=p.h8-sum(v for k,v in parts.items() if k not in comb)
    assert (hs['jz']-hs['x8']).abs().max()<1.e-4
    post.update(p.finish_many(hs))
    post['x7']=x7trial(p,p.z-J(p.z))
    post['x9']=p.h9-J(p.h9)
    post['x9write']=p.h9-J(p.h9-p.h8)
    post['noFinalInteraction']=p.h9-J(p.h9)
    for k,h in post.items():z['out_'+k]=select(p,h,y)
    return npdict(z)
def run(n,f,case,tag):
    dest=out/f'{case}_cross_{tag}.npz'
    if dest.exists():return
    mode,v=tag.split('_')
    if mode=='reserved':
        g=next(csv.DictReader(open(log/f'{case}_reserved_gate.csv')))
        assert g['level']=='strong' and g['selective']=='True'
    meta=load(mode,int(v))
    arr=[]
    for k in range(0,len(meta),64):
        z=meta[k:k+64]
        assert all(q['id']==k+i and q['cf']==((i+k)^8) for i,q in enumerate(z))
        x=gpu([q['ids'] for q in z]);y=gpu([q['labels'] for q in z])
        p=Matrix(n,f,x,gpu([[136]]*len(x)),k==0)
        arr.append(semantic_batch(p,y,gpu([106+11*q['order'] for q in z]),k))
        if k%384==0:print(case,tag,k,peak(),flush=True)
    z=merge(dest,arr)
    ref=np.load(out/f'{case}_native_{tag}.npz')
    assert abs(ref['answer'][:,:8]-z['out_A'][:,:8]).mean()<.001
    if mode!='reserved':
        prior=np.load(out/f'{case}_sem_{tag}.npz')
        for t in ['B','C','D','E','q8phrase','q7other']:
            assert abs(prior[t][:,:8]-z['out_'+t][:,:8]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for item in sys.argv[2:]:run(n,f,case,item)

