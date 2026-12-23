"""P3: four exact additive components before gates, and independent TokMix interventions."""
from bridge import *
from itertools import product
masks=[''.join(k for k,i in zip('OPDT',ids) if i) or 'old' for ids in product([0,1],repeat=4)]
def factor(p,d,old,new,aold,anew,prefix='fact'):
    # O: all raw positions.  P: predictable + local correction. D: remaining. T: after 128.
    diff=anew-aold
    vals=p.f7
    first=read(diff[...,:128],vals[:,:,:128]-d)
    rest=histD(diff,d)
    tail=read(diff[...,128:],vals[:,:,128:])
    raw=new[...,:128]-old[...,:128]
    assert (first+rest+tail-(new[...,128:]-old[...,128:])).abs().max()<1.e-4
    out={}
    for key in masks:
        r=old[...,:128]+(raw if 'O' in key else 0)
        f=old[...,128:]+(first if 'P' in key else 0)+(rest if 'D' in key else 0)+(tail if 'T' in key else 0)
        out[prefix+key]=torch.cat((r,f),-1)
    out[prefix+'OPDT']=new
    return out
def tokmix(p,semantic=False):
    """Intervene at L8 only, before first norm or post-attention second norm."""
    n=p.n;ma=n.tok_mixer_attn;mf=n.tok_mixer_ffn;mo=n.ffn
    s=p.s;h=p.z;mixA=ma(8,s);mixF=mf(8,s)
    a=n.tokmix_alpha_attn[8];f=n.tokmix_alpha_ffn[8]
    def attic(left,m):return n.n1[8](left+a*m)
    def ffinput(v,m):return n.n2[8](v+f*m)
    def run(xn,fm,old=False):
        r=p.r7 if old else native_sdpa(p.project_q(8,xn),p.k,p.v,p.m8)
        v=h+p.project(8,xn,r)
        return v+mo(ffinput(v,fm),8,n.shared_stage_map[8])
    currA=same(s[-1],mixA);currF=same(s[-1],mixF)
    focus=attic(h,currA)
    hs={'tok_a':run(focus,mixF),'tok_f':run(p.xn,currF),
        'tok_both':run(focus,currF),'tok_bothOld':run(focus,currF,True),'tok_fOld':run(p.xn,currF,True),'tok_aOld':run(focus,mixF,True)}
    xin=p.xf(8,p.d,s);alt=ffinput(p.d,currF)
    def isolate(inputs,r,sg):
        typ=mo.gates[8](r.flatten(0,1))
        shared=mo.sh_gate[8](sg.flatten(0,1))
        h1=mo.gates[8].register_forward_hook(lambda *_:typ)
        h2=mo.sh_gate[8].register_forward_hook(lambda *_:shared)
        try:return p.d+mo(inputs,8,n.shared_stage_map[8])
        finally:h1.remove();h2.remove()
    hs.update(tok_route=isolate(xin,alt,xin),tok_input=isolate(alt,xin,xin),tok_gate=isolate(xin,xin,alt),tok_null=isolate(xin,xin,xin))
    if semantic:
        ids=torch.arange(len(h),device=h.device)
        for name,perm in [('phrase',ids^2),('other',ids^1)]:
            for key,L,R in [('current',h[perm],mixA),('history',h,mixA[perm]),('joint',h[perm],mixA[perm])]:
                q=p.project_q(8,attic(L,R))
                hs[key+name]=p.after_read(native_sdpa(q,p.k,p.v,p.m8))
    return hs
def extra(p,d,salt,semantic):
    a=p.att
    reads=factor(p,d,p.r7,p.r8,a[7],a[8])
    hs=tokmix(p,semantic)
    if semantic:
        # All donor Q used against recipient K, V and mask. Each minibatch contains entire matched groups.
        rec=torch.arange(len(p.z),device='cuda')
        ref=without(p.r8,histD(a[8],d))
        D8=histD(a[8],d)
        wb=p.project(8,p.xn,ref);dwr=p.ar-wb
        for t in [7,8,9]:
            aa={key:att(p.q[t][idx],p.k,p.m8) for key,idx in [('own',rec),('phrase',rec^2),('other',rec^1)]}
            RR={key:read(g,p.v) for key,g in aa.items()}
            for src,weight in aa.items():
                k=str(t)+src
                U=histD(weight,d)
                reads['q'+k]=RR[src]
                reads['d'+k]=withD(ref,U)
                reads['eq'+k]=withD(ref,same(U,D8))
                u=p.project(8,p.xn,reads['d'+k])-wb
                wm=same(u,dwr)
                h=p.z+wb+wm
                hs['wr'+k]=h+p.ffn(8,h,p.s)
                # Normalize q and logits' entropy for full-read control
                if src!='own':
                    index=rec^(2 if src=='phrase' else 1)
                    qa=same(p.q[t][index],p.q[t])
                    reads['nq'+k]=read(att(qa,p.k,p.m8),p.v)
                    reads['hq'+k]=read(sharpen(p.q[t][index],p,p.att[t]),p.v)
            if t==8:
                reads.update(factor(p,d,RR['other'],RR['phrase'],aa['other'],aa['phrase'],prefix='ask'))
        # Transplant L8 increments, preserve magnitude per token and receiver's state.
        for key,x in [('att',p.ar),('renew',p.ar-p.ao),('expert',p.moe)]:
            for which,idx in [('phrase',rec^2),('opposite',rec^8),('random',rec)]:
                u=rnglike(x,salt+122359) if which=='random' else x[idx]
                s=same(u,x)
                if key=='expert':h=p.d+s
                else:
                    y=p.z+s if key=='att' else p.fo+s
                    h=y+p.ffn(8,y,p.s)
                hs['move'+key+which]=h
    for group in chunks(reads,8):hs.update(p.swap8(group))
    final=p.finish_many(hs,block=8)
    return final,hs
def test(n,f,m,b,x,y,check=False,salt=0):
    p,y=panel(n,f,x,check)
    vs,pred,mu,d=decompose(p,m)
    post,hs=extra(p,d,salt,False)
    post.update(A=p.h9,B=p.finish(p.ao+p.z+p.ffn(8,p.fo,p.s)))
    res={k:p.ce(v,y) for k,v in post.items()}
    res['target']=y
    return npdict(res)
def natural_run(case,split):
    n,f=boot(case); m,b=readmaps(case)
    data=gpu(getdata(split));t=time.time()
    items=[]
    for j,x in enumerate(data.split(32)):
        items.append(test(n,f,m,b,x,None,j==0,salt=j))
        if j%6==0:print(case,split,j,peak(),round(time.time()-t,2),flush=True)
    result=merge(out/f'{case}_parts_{split}.npz',items)
    ref=np.load(out/f'{case}_bridge_{split}.npz')
    assert np.array_equal(result['target'],ref['target'])
    for k,key in [('factold','B'),('B','B'),('factOPDT','A'),('A','A'),('tok_null','A')]:
        err=np.abs(result[k]-ref['ce_'+key]).mean()
        print(k,err)
        assert err<.001
if __name__=='__main__':
    with torch.no_grad():natural_run(*sys.argv[1:3])
