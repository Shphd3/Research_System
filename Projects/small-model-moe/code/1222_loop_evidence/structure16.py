"""Structural control for H16. Reconstruct a layer's normalized input from all of its normalized keys.
No true per-token scale or original slots are used by decode/fused. Diagnostics are separate.
"""
from fit import *
from store import e2
def flat(x):return x.transpose(1,2).flatten(-2)
def heads(x):return x.unflatten(-1,(4,128)).transpose(1,2)
def decode_init(net,t):
    j=net.body_layer_map[t-1]
    w=net.body_wk[j].weight.detach().cpu().double()
    u,s,vT=torch.linalg.svd(w,full_matrices=True)
    assert w.shape==(512,384)
    rank=int((s>s.max()*1.e-7).sum())
    g=net.n1[t].w.double();gg=net.kn_b[j].w.double()
    print('W',t,rank,float(s[0]),float(s[-1]),'cond',float(s[0]/s[-1]),'min learns',g.abs().min().item(),gg.abs().min().item(),flush=True)
    assert rank==384 and min(g.abs().min().item(),gg.abs().min().item())>0
    left=(vT.T/s)@u[:,:384].T
    assert torch.allclose(left@w,torch.eye(384,dtype=torch.float64),atol=1e-9)
    N=u[:,384:]
    info=dict(rank=rank,largest=float(s[0]),smallest=float(s[-1]),condition=float(s[0]/s[-1]),min_in=float(g.abs().min()),min_key=float(gg.abs().min()))
    return dict(t=t,j=j,left=left.cuda(),null=N.view(4,128,128).cuda(),ig=g,kg=gg,info=info)
def restore_input(net,K,basis,method='solve'):
    n=K.size(-2)
    c=net.cos[:,:,:n];s=net.sin[:,:,:n]
    direction=apply_rope_q(K.double(),c.double(),-s.double())/basis['kg']
    if method=='equal':
        scales=torch.ones_like(direction[...,:1])
        g=None
    else:
        P=(direction@basis['null']).transpose(1,2) # [B,T,4,128]
        g=P@P.transpose(-2,-1)
        # system G + 11^T has well-defined solution when zero eigenvector is unique and nonorthogonal to ones
        b=torch.ones_like(g[...,:1])
        scales=torch.linalg.solve(g+1.,b).transpose(1,2)
    x=flat(direction*scales)@basis['left'].T
    mag=(x/basis['ig']).square().mean(-1,True).sqrt()
    return (x/mag.clamp_min(1.e-20)).float(),g,scales
def recover(net,K,basis,method='solve'):
    x,g,s=restore_input(net,K,basis,method)
    value=heads(net.body_wv[basis['j']](x))
    gate=None if net.arm=='latest' else net.slot_gates[2 if basis['t']==4 else 3](x).unflatten(-1,(4,-1)).softmax(-1).transpose(1,2)
    return value,gate,g,s
def fused(v0,v4,v7,f4,b,a):
    def w(x,k):return x[...,k:k+1]
    r=(f4-w(b,0)*v0-w(b,3)*v4)/(w(b,1)+w(b,2)).clamp_min(1.e-10)
    pred=w(a,0)*v0+w(a,3)*v4+w(a,4)*v7+(w(a,1)+w(a,2))*r
    two=(w(a,0)*v0+w(a,4)*v7)/(w(a,0)+w(a,4)).clamp_min(1.e-10)
    return pred,two
def structural(net,keys4,keys7,v0,f4,bases,method='solve'):
    v4,b,g4,s4=recover(net,keys4,bases[4],method)
    v7,a,g7,s7=recover(net,keys7,bases[7],method)
    if net.arm=='latest':pred=two=v7
    else:pred,two=fused(v0,v4,v7,f4,b,a)
    return dict(pred=pred,two=two,v4=v4,v7=v7,g4=g4,g7=g7,s4=s4,s7=s7,a=a,b=b)
def cached(p,bases,method='solve',fmt=None,shuffle=False):
    def freeze(x):
        x=x[:,:,:128]
        return x if fmt is None else x.to(fmt).float()
    k4,k7=freeze(p.k4),freeze(p.k)
    if shuffle:k7=wrong(k7)
    return structural(p.n,k4,k7,freeze(p.v0),freeze(p.f4),bases,method)
def oracle(p):
    """Identity check only, forbidden predictor inputs isolated."""
    v0,v1,v2,v4,v7=(p.raw[t][:,:,:128] for t in [0,1,2,4,7])
    b,a=p.slot[4][:,:,:128],p.slot[7][:,:,:128]
    rawpred,two=fused(v0,v4,v7,p.f4[:,:,:128],b,a)
    c=(a[...,1]*b[...,2]-a[...,2]*b[...,1])/(b[...,1]+b[...,2]).clamp_min(1.e-10)
    residual=c[...,None]*(v1-v2)
    err=(p.f7[:,:,:128]-rawpred-residual).abs()
    return rawpred,residual,err,c
def exact(p):
    v=[p.raw[t][:,:,:128].double() for t in [0,1,2,4,7]]
    b,a=p.slot[4][:,:,:128].double(),p.slot[7][:,:,:128].double()
    val4=sum(b[...,j:j+1]*u for j,u in enumerate(v[:4]))
    val7=sum(a[...,j:j+1]*u for j,u in enumerate(v))
    pred,_=fused(v[0],v[3],v[4],val4,b,a)
    c=(a[...,1]*b[...,2]-a[...,2]*b[...,1])/(b[...,1]+b[...,2])
    err=(val7-pred-c[...,None]*(v[1]-v[2])).abs().amax((-3,-2,-1))
    return err,(b[...,1]+b[...,2]).amin((1,2)),((a[...,1]+a[...,2])/(b[...,1]+b[...,2])).amax((1,2))

def crossfit(n,f,case):
    data=gpu(getdata('fit'));g=0;su=0;t1=time.time()
    for j,x in enumerate(data.split(48)):
        p,y=panel(n,f,x,j==0)
        z=p.features()
        X=torch.cat([flat(z[k]) for k in ['K7','V0','K4','F4','F7']]+[flat(p.raw[7][:,:,:128])],-1).flatten(0,1).double()
        g=g+X.T@X;su=su+X.sum(0)
    mu=su/(len(data)*128)
    cov=g/(len(data)*128)-mu[:,None]*mu[None]
    outreg={}
    for key,width in [('key',512),('simple',1024),('all',2048)]:
        sd=cov.diag()[:width].sqrt().clamp_min(1.e-9)
        xt=cov[:width,2048:]/sd[:,None]
        xx=cov[:width,:width]/sd[None]/sd[:,None]
        w=torch.linalg.solve(xx+.01*torch.eye(width,device='cuda'),xt)/sd[:,None]
        outreg[key]=(w.float(),(mu[2048:]-mu[:width]@w).float())
    torch.save(outreg,out/(case+'_cross.pt'))
    print('crossfit',round(time.time()-t1,2))
    return outreg
def crosspred(feat,model):
    x=torch.cat([flat(feat[k]) for k in ['K7','V0','K4','F4']],-1)
    y={}
    for key,(w,b) in model.items():
        out=x[...,:w.size(0)]@w+b
        y['cross'+key]=heads(out[...,:512])
        y['raw'+key]=heads(out[...,512:])
    return y
def test(p,y,bases,m,wider,first):
    feat,reg0,mu,d=decompose(p,m)
    target=feat['F7'];t=target.size(0)
    cr=crosspred(feat,wider)
    true=p.ce(p.h9,y)
    res={'target':y,'native':true,'F_ref':e2(target),'R_ref':sum(e2(read(a[...,:128],target)) for a in p.att.values())}
    true_logits=p.logits(p.h9).log_softmax(-1)
    best=true_logits.argmax(-1)
    options={'joint':reg0,'block':reg0+mu,'truth':target,**{k:v for k,v in cr.items() if k.startswith('cross')}}
    for key,method,fmt,shuffle in [('solve','solve',None,False),('unit','equal',None,False),('b16','solve',torch.bfloat16,False),('f16','solve',torch.float16,False),('wrong','solve',None,True)]:
        r=cached(p,bases,method,fmt,shuffle)
        options[key]=r['pred']
        if p.n.arm!='latest':
            if key=='solve':
                options['two']=r['two']
                options['two_bare']=r['v7']
                options['twoHalf']=(r['v7']+p.v0[:,:,:128])*.5
                for t0,abc in [(7,'a'),(4,'b')]:
                    res[f'gate{t0}err']=(r[abc]-p.slot[t0][:,:,:128]).abs().mean((1,2,3))
            elif key=='b16':options['twoB']=r['two']
        for ix in [4,7]:
            raw=p.raw[ix][:,:,:128]
            res[f'V{ix}_ref']=e2(raw)
            res[f'V{ix}_'+key]=e2(r[f'v{ix}']-raw)
            if key in ('solve','b16'):
                ev=torch.linalg.eigvalsh(r[f'g{ix}'].cpu()).clamp_min(0).sqrt()
                res[f'sig{ix}_{key}']=ev
                res[f'bad{ix}_{key}']=(r[f's{ix}']<=0).any(1).squeeze(-1).float()
        if key=='solve':options['solve4']=r['pred']+blocks(target-r['pred'])
    for key in ['rawkey','rawsimple','rawall']:res['V7_'+key]=e2(cr[key]-p.raw[7][:,:,:128])
    if p.n.arm!='latest':
        val,err,defect,c=oracle(p)
        options['oracle']=val
        res['erridentity']=defect.amax((1,2,3));res['coef_abs']=c.abs().mean((1,2))
        res['identitygap']=e2((target-options['solve'])-err)
        # Retain the FP32 failure indicator. Separately test the algebraic identity
        # from the same slots and coefficients with both mixtures accumulated in FP64.
        res['fp32_fail']=(res['erridentity']>=1.e-4).float()
        res['err64'],res['min_beta'],res['max_gain']=exact(p)
        assert res['err64'].max()<1.e-4
        assert res['min_beta'].min()>1.e-10
    for key,x in options.items():
        res['F_'+key]=e2(x-target)
        res['R_'+key]=sum(e2(read(a[...,:128],x-target)) for a in p.att.values())
    for group in chunks(options,8):
        hs=p.swap(group)
        for key,h in hs.items():
            logits=p.logits(h).log_softmax(-1)
            res['loss_'+key]=-logits.gather(-1,y[...,None]).squeeze(-1)-true
            res['KL_'+key]=(true_logits.exp()*(true_logits-logits)).sum(-1)
            res['top_'+key]=(best!=logits.argmax(-1)).float()
    return npdict(res)
def entry(case,splits):
    n,f=boot(case);bases={t:decode_init(n,t) for t in (4,7)}
    statfile(case+'_ranks.csv',[dict(t=k,**v['info']) for k,v in bases.items()])
    m,b=readmaps(case)
    if (out/(case+'_cross.pt')).exists():wider=torch.load(out/(case+'_cross.pt'),map_location='cuda',weights_only=True)
    else:wider=crossfit(n,f,case)
    for split in splits:
        dest=out/f'{case}_struct_{split}.npz'
        if dest.exists():continue
        data=gpu(getdata(split)); t=time.time();items=[]
        for j,x in enumerate(data.split(24)):
            p,y=panel(n,f,x,j==0)
            z=test(p,y,bases,m,wider,j==0)
            items.append(z)
            if j%8==0:print(case,split,j,peak(),round(time.time()-t,2),flush=True)
        allv=merge(dest,items)
        print('DONE',case,split,round(time.time()-t,2),float(allv['erridentity'].max()) if n.arm!='latest' else '-',flush=True)
        assert abs(allv['loss_truth']).mean()<.001
if __name__=='__main__':
    with torch.no_grad():entry(sys.argv[1],sys.argv[2:])
