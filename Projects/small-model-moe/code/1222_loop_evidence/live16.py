"""All completed positions, true live diagonal, read at the next token. Vectorized exact attention mask."""
from joint16 import panel_x,from_writer
from structure16 import *
from store import e2
def proj(n,u,t):
    idx=1 if t==4 else 2;N=u.size(1)
    k,v=n._proj_kv(u,n.cos[:,:,:N],n.sin[:,:,:N],n.body_wk[idx],n.body_wv[idx],t,idx)
    a=n.slot_gates[idx+1](u).unflatten(-1,(4,-1)).softmax(-1).transpose(1,2)
    return k,v,a
def closed(p,k,v,keep=True):
    """Substitute each prior F7 or K7. Preserve true self including the denominator before softmax."""
    n=p.n;h=p.x6;src=p.s6.copy()
    ix=p.idx[:,None,:,None];I=ix.expand(-1,8,-1,1)
    diag=ix.expand(-1,8,-1,128)
    kd=rep(p.k).gather(2,diag)
    fix=rep(p.f7-v).gather(2,diag)
    for t in [7,8,9]:
        z=p.an(t,h,src)
        q=p.project_q(t,z)
        a=score(q,k)
        if keep:a=a.scatter(-1,I,(q*kd).sum(-1,True)/math.sqrt(128))
        a=a.masked_fill(~(p.m8 if t==8 else p.m9),-torch.inf).softmax(-1)
        vmain=read(a,v)
        if keep:vmain=vmain+a.gather(-1,I)*fix
        ro=torch.cat([read(a,p.v0),vmain],-1)
        x=h+p.project(t,z,ro)
        h=x+p.ffn(t,x,src)
        src.append(unit_rms(h))
    return h
def candidate(p,bases):
    n=p.n;k=p.k;v0=p.v0;f4=p.f4;f7=p.f7
    nword=k.shape[2]
    v0emb=heads(n.attn0_wv(n.n1[0](n.emb(p.x))))
    assert (v0emb-v0).abs().max()<1.e-5
    read=structural(n,p.k4,k,v0,f4,bases)
    k4,v4,b=proj(n,p.writer[4],4)
    kn,v7,a=proj(n,p.writer[7],7)
    pred,two=fused(v0,v4,v7,f4,b,a)
    altk,altv,alta=proj(n,p.writer[4],7)
    altf=fused(v0,v4,altv,f4,b,alta)[0]
    old=a[...,1:4].sum(-1,True)
    direct=a[...,0:1]*v0+a[...,4:5]*v7
    prior=(f4-b[...,0:1]*v0)/(1.-b[...,0:1]).clamp_min(1.e-8)
    estimate=read['pred']
    assert (k4-p.k4).abs().mean()<1e-5 and (kn-k).abs().mean()<1e-5
    states={'truth':(k,f7,True),'solve':(k,estimate,True),'incSelf':(k,estimate,False),
            'first':(k,torch.cat([estimate[:,:,:128],f7[:,:,128:]],2),True),
            'writer':(kn,pred,True),'two':(kn,two,True),'omit':(kn,direct,True),
            'mean':(kn,direct+old*f4,True),'beta':(kn,direct+old*prior,True),
            'oldK':(altk,f7,True),'oldF':(k,altf,True),'oldBoth':(altk,altf,True)}
    return states,e2(v0emb-v0),e2(v0)
def batch(p,y,bases):
    test,lexErr,lexRef=candidate(p,bases)
    ref=p.logits(p.h9).log_softmax(-1)
    def actual(l):return -l.gather(-1,y[...,None]).squeeze(-1)
    z=dict(target=y,ref=actual(ref),winner=ref.argmax(-1),Fref=e2(p.f7),Kref=e2(p.k),lexErr=lexErr,lexRef=lexRef)
    for label,(k,v,current) in test.items():
        h=closed(p,k,v,current)
        logp=p.logits(h).log_softmax(-1)
        z['nll_'+label]=actual(logp)
        z['top_'+label]=logp.argmax(-1).int()
        z['kl_'+label]=(ref.exp()*(ref-logp)).sum(-1)
        z['F_'+label]=e2(v-p.f7)
        z['K_'+label]=e2(k-p.k)
        if label=='truth':
            z['mae']=(logp-ref).abs().mean(-1)
            assert z['mae'].mean()<.001
    return npdict(z)
def run(n,f,case,tag,bases):
    dest=out/f'{case}_live_{tag}.npz'
    if dest.exists():return
    data=gpu(getdata(tag));bs=4 if tag=='maxctx' else 24
    blocks=[]
    for j,x in enumerate(data.split(bs)):
        q=torch.arange(x.size(1)-33,x.size(1)-1,device=x.device).expand(len(x),-1)
        p=panel_x(n,f,x[:,:-1],q,j==0)
        blocks.append(batch(p,x[:,-32:],bases))
        if j%12==0:print(case,tag,j,peak(),flush=True)
    z=merge(dest,blocks)
    assert np.array_equal(z['target'],data[:,-32:].cpu().numpy())
    if tag=='news':
        s=np.load(out/f'{case}_joint_news.npz')
        assert abs(z['nll_first']-s['nll_solve_A']).mean()<.001
    print('DONE',case,tag,'MAE',float(z['mae'].mean()),flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        bases={t:decode_init(n,t) for t in (4,7)}
        for tag in sys.argv[2:]:run(n,f,case,tag,bases)

