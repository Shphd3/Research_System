"""Structural replacement followed by *new* recipient questions and interventions on the reconstructed trajectory."""
from structure16 import *
from qualify import select
from tasks import load
from store import project as proj
from copy import copy
def panel_x(n,f,x,idx,verify=False):
    keep={};fn=n._proj_kv
    def wrap(z,c,s,k,v,t,j):
        if t in (4,7):keep[t]=z
        return fn(z,c,s,k,v,t,j)
    n._proj_kv=wrap
    try:p=Matrix(n,f,x,idx,verify)
    finally:n._proj_kv=fn
    p.writer=keep
    return p
def replace(p,key,new,verify=False):
    """Selected positions. The first 128 (long 496) K/F can change. Prior L7 FFN and gates re-run."""
    n=p.n;h=new.size(2)
    assert h<=int(p.idx.min()) and key.shape==new.shape
    r=copy(p)
    r.k=torch.cat((key,p.k[:,:,h:]),2)
    r.f7=torch.cat((new,p.f7[:,:,h:]),2)
    r.v=torch.cat([p.v0,r.f7],-1)
    r.r7=native_sdpa(p.q[7],r.k,r.v,r.m9)
    z=p.x6+r.project(7,p.xn7,r.r7)
    r.z=z+r.ffn(7,z,p.s6)
    r.s=p.s6+[unit_rms(r.z)]
    r.xn=r.an(8,r.z,r.s)
    r.q={7:p.q[7],8:r.project_q(8,r.xn)}
    r.r8=native_sdpa(r.q[8],r.k,r.v,r.m8)
    r.ar=r.project(8,r.xn,r.r8)
    r.ao=r.project(8,r.xn,r.r7)
    r.d=r.z+r.ar
    r.fo=r.z+r.ao
    r.h8=r.d+r.ffn(8,r.d,r.s)
    r.h9=r.finish(r.h8)
    if verify:assert (p.logits(r.h9)-p.logits(p.h9)).abs().mean()<.001
    return r
def changed(p,ab=True,semantic=False):
    if not ab:return {'A':p.h9}
    states=dict(B=p.fo+p.ffn(8,p.fo,p.s))
    if semantic:
        states.update(C=p.d,D=p.fo,E=p.z)
        ii=torch.arange(len(p.z),device='cuda')
        for t in (7,8):
            for kind,mask in [('phrase',2),('other',1)]:
                q=p.q[t][ii^mask];read=native_sdpa(q,p.k,p.v,p.m8)
                states[f'q{t}'+kind]=p.after_read(read)
    return dict(A=p.h9,**p.finish_many(states))
def older(n,f,case,bases):
    """Same calibration sets. Fit P(K7,F7|K4,F4,V0) and 16-D basis after the structural predictor."""
    path=out/f'{case}_older.pt'
    if path.exists():return torch.load(path,weights_only=True,map_location='cuda')
    s=0;g=0
    for j,x in enumerate(gpu(getdata('fit')).split(48)):
        p,y=panel(n,f,x,j==0)
        z=p.features()
        xx=torch.cat([flat(z[v]) for v in ['K4','F4','V0','K7','F7']],-1).flatten(0,1).double()
        s=s+xx.sum(0);g=g+xx.T@xx
    avg=s/(1024*128); C=g/(1024*128)-avg[:,None]*avg[None]
    std=C.diag()[:1536].sqrt().clamp_min(1.e-9)
    aa=C[:1536,:1536]/std[None]/std[:,None]
    xy=C[:1536,1536:]/std[:,None]
    W=torch.linalg.solve(aa+.01*torch.eye(1536,device='cuda'),xy)/std[:,None]
    intercept=avg[1536:]-avg[:1536]@W
    dG=0;aG=0
    for j,x in enumerate(gpu(getdata('cal')).split(40)):
        p,y=panel(n,f,x,j==0)
        pred=cached(p,bases)['pred']
        d=center(p.f7[:,:,:128]-pred)
        dG=dG+gram(d)
        for a in p.att.values():aG=aG+gram(perblock(a,d))
    stored=dict(W=W.float(),b=intercept.float(),D=eigen(aG)[1].float(),delta=eigen(dG)[1].float())
    torch.save(stored,path)
    return stored
def old_pred(p,h,fit):
    n=p.n;v=p.features(end=h)
    z=torch.cat([flat(v[t]) for t in ['K4','F4','V0']],-1)
    k,f=(heads(x) for x in (z@fit['W']+fit['b']).chunk(2,-1))
    kk=n.kn_b[2](k/n.kn_b[2].w)
    def rot(q):return apply_rope_q(q,n.cos[:,:,:h],n.sin[:,:,:h])
    return rot(k),rot(kk),f
def from_writer(p,h,fmt=None):
    """A separate storage comparator: normalized x4 and x7 instead of K4 and K7. All four distinct sources charged."""
    n=p.n;vs={};gates={};keys={}
    def st(x):return x if fmt is None else x.to(fmt).float()
    for t,j,q in [(4,1,4),(7,2,5)]:
        x=st(p.writer[t][:,:h])
        keys[t],vs[t]=n._proj_kv(x,n.cos[:,:,:h],n.sin[:,:,:h],n.body_wk[j],n.body_wv[j],t,j)
        if n.arm!='latest':gates[t]=n.slot_gates[q-2](x).unflatten(-1,(4,q)).softmax(-1).transpose(1,2)
    val=vs[7] if n.arm=='latest' else fused(st(p.v0[:,:,:h]),vs[4],vs[7],st(p.f4[:,:,:h]),gates[4],gates[7])[0]
    return keys[7],val,keys[4]
def from_vonly(p):
    # Pure V7 in NoMix only. Reconstruct K by left-inverting the raw V weight matrix.
    n=p.n;assert n.arm=='latest'
    W=n.body_wv[2].weight.detach().cpu().double()
    inv=torch.linalg.pinv(W).cuda().float()
    x=flat(p.f7[:,:,:128])@inv.T
    k=heads(n.body_wk[2](x))
    return apply_rope_q(n.kn_b[2](k),n.cos[:,:,:128],n.sin[:,:,:128])
def batch(p,y,bases,fit,m,b,semantic,long=False,first=False):
    n=p.n
    h=496 if long else 128
    K=p.k[:,:,:h];F7=p.f7[:,:,:h]
    def src(fmt=None):
        def val(x):return x[:,:,:h] if fmt is None else x[:,:,:h].to(fmt).float()
        return structural(n,val(p.k4),val(p.k),val(p.v0),val(p.f4),bases)
    direct=src()
    cmp=src(torch.bfloat16)
    test={'native':(K,F7),'solve':(K,direct['pred']),'bf':(K,cmp['pred'])}
    X,Xv,K4=from_writer(p,h)
    test['writer']=(X,Xv)
    Xb,Xvb,K4b=from_writer(p,h,torch.bfloat16)
    test['writerB']=(Xb,Xvb)
    z=dict(k4_error=e2(K4-p.k4[:,:,:h]),k4_ref=e2(p.k4[:,:,:h]),k4b_error=e2(K4b-p.k4[:,:,:h]),k7_error=e2(X-K),k7_ref=e2(K))
    if not long:
        v=p.features();joint=reg(m['joint'],v)
        test['joint']=(K,joint)
        test['shift']=(K,wrong(direct['pred']))
        if not semantic:
            kp,ks,fp=old_pred(p,h,fit)
            test.update(olderK=(kp,F7),normK=(ks,F7),olderF=(K,fp),both=(ks,fp),bothRaw=(kp,fp))
            if n.arm=='latest':test['inverseV']=(from_vonly(p),F7)
            z['olderK_err']=e2(ks-K);z['olderF_err']=e2(fp-F7);z['F_ref']=e2(F7)
        if n.arm!='latest':
            test['two']=(K,direct['two'])
            err=F7-direct['pred'];d=center(err);block=F7-d
            test['pool']=(K,block)
            for key,u in [('D',fit['D']),('delta',fit['delta']),('random',b['random'])]:
                test[key+'16']=(K,block+proj(d,u,16))
            gD=torch.cat([cg(perblock(a,d)) for a in p.att.values()],2)
            z['D_ref']=e2(gD)
            z['D_left']=e2(gD-proj(gD,fit['D'],16))
            z['delta_ref']=e2(d);z['delta_left']=e2(d-proj(d,fit['D'],16))
    if not semantic:ref=p.logits(p.h9).log_softmax(-1)
    for name,(k,v) in test.items():
        r=replace(p,k,v,verify=name=='native' and first)
        post=changed(r,ab=name in ['native','solve','joint','bf','shift','writer','two'] and not long,semantic=semantic)
        for key,vec in post.items():
            label=name+'_'+key
            if semantic:z['a_'+label]=select(r,vec,y)
            else:
                logits=r.logits(vec).log_softmax(-1)
                z['nll_'+label]=-logits.gather(-1,y[...,None]).squeeze(-1)
                z['kl_'+label]=(ref.exp()*(ref-logits)).sum(-1)
                z['top_'+label]=(ref.argmax(-1)!=logits.argmax(-1)).float()
    z['target']=y
    return npdict(z)
def run(case,split,n,f,bases,fit,m,b):
    dest=out/f'{case}_joint_{split}.npz'
    if dest.exists():return
    sem=split.startswith(('action','direct'));long=split=='long'
    if sem:
        mode,v=split.split('_')
        t=load(mode,int(v))
        data=gpu([z['ids'] for z in t]);labels=gpu([z['labels'] for z in t])
    else:data=gpu(getdata(split))
    items=[];t0=time.time();bs=64 if sem else (8 if long else 32)
    for j,x in enumerate(data.split(bs)):
        if sem:
            y=labels[j*bs:j*bs+len(x)]
            idx=gpu([[136]]*len(x));seq=x
        else:
            seq=x[:,:-1];y=x[:,-32:]
            idx=torch.arange(seq.size(1)-32,seq.size(1),device='cuda').expand(len(x),-1)
        p=panel_x(n,f,seq,idx,j==0)
        items.append(batch(p,y,bases,fit,m,b,sem,long,j==0))
        if j%8==0:print(case,split,j,round(time.time()-t0,1),peak(),flush=True)
    z=merge(dest,items)
    if sem:
        ref=np.load(out/f'{case}_sem_{split}.npz')
        for k in ['A','B','C','D','E','q7phrase','q7other','q8phrase','q8other']:
            assert np.abs(z['a_native_'+k][:,:8]-ref[k][:,:8]).mean()<.001
    else:
        assert np.array_equal(z['target'],data[:,-32:].cpu().numpy())
        obj=out/f'{case}_struct_{split}.npz'
        if obj.exists():
            ref=np.load(obj)
            assert np.abs(z['nll_solve_A']-z['nll_native_A']-ref['loss_solve']).mean()<.001
    print('DONE',case,split,round(time.time()-t0,2),flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        bases={t:decode_init(n,t) for t in (4,7)};fit=older(n,f,case,bases)
        m,b=readmaps(case)
        for split in sys.argv[2:]:run(case,split,n,f,bases,fit,m,b)
