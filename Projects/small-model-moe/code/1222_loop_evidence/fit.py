"""Fit standardized per-KV-head ridge maps. Separate, unseen calibration data choose orthogonal bases."""
from replay import *
from collections import OrderedDict
order=['K4','F4','V0','K7','F7']
preds=OrderedDict(F4=['F4'],K4F4=['K4','F4'],V0=['V0'],K7=['K7'],simple=['K7','V0'],joint=['K4','F4','K7','V0'],shallow=['K4','V0'])
def eigen(c):
    w,v=torch.linalg.eigh(c.double().cpu())
    return w.flip(-1).cuda(),v.flip(-1).cuda()
def fitreg(n,f,case,b):
    begin=time.time()
    data=gpu(getdata('fit'))
    s=0;g=0
    for j,x in enumerate(data.split(b)):
        p,y=panel(n,f,x,j==0)
        feats=p.features()
        a=torch.cat([feats[k] for k in order],-1)
        g=g+gram(a);s=s+a.double().sum((0,2))
        if j%8==0:print('fit',j,peak(),round(time.time()-begin,2),flush=True)
    N=len(data)*128
    avg=s/N;cov=g/N-avg[...,None]*avg[:,None,:]
    result={}
    def ix(ks):return torch.tensor([128*order.index(k)+a for k in ks for a in range(128)],device='cuda')
    for name,ks in preds.items():
        i=ix(ks);t=ix(['F4' if name=='shallow' else 'F7'])
        mean=avg[:,i];std=cov.diagonal(dim1=1,dim2=2)[:,i].sqrt().clamp_min(1e-9)
        xx=cov[:,i][:,:,i]/std[...,None]/std[:,None,:]
        xy=cov[:,i][:,:,t]/std[...,None]
        val,U=eigen(xx)
        for w,tag in ([(len(i),name),(128,name+'128')] if len(i)>128 else [(128,name)]):
            u=U[:,:,:w]
            W=(u/(val[:,None,:w]+.01))@(u.transpose(1,2)@xy)
            W=W/std[...,None]
            bias=avg[:,t]-torch.einsum('hd,hdo->ho',mean,W)
            result[tag]=dict(keys=ks,W=W.float(),b=bias[:,None].float(),p=w)
    torch.save(result,out/(case+'_ridge.pt'))
    print('fit done',len(result),N,round(time.time()-begin,2),flush=True)
    return result
def reg(model,data):
    a=torch.cat([data[k] for k in model['keys']],-1)
    return a@model['W']+model['b']
def taskgrad(p,y,values):
    # derivative of the sum of natural NLLs for a document, not answer-derived input at evaluation
    with torch.enable_grad():
        val=values.detach().clone().requires_grad_(True)
        h=p.swap({'f':val})['f']
        loss=p.ce(h,y).sum()
        grad,=torch.autograd.grad(loss,val)
        assert torch.isfinite(grad).all()
    with torch.no_grad():
        return center(grad),float((p.ce(h,y)-p.ce(p.h9,y)).abs().mean())
def calib(n,f,case,regression,b):
    t=time.time();data=gpu(getdata('cal'));avg=0;g={'delta':0,'D':0,'gradient':0};err=[]
    for j,x in enumerate(data.split(b)):
        p,y=panel(n,f,x,j==0)
        v=p.features();e=v['F7']-reg(regression['joint'],v)
        d=center(e)
        avg=avg+e.double().sum((0,2));g['delta']=g['delta']+gram(d)
        for a in p.att.values():g['D']=g['D']+gram(perblock(a,d))
        grad,diff=taskgrad(p,y,v['F7']);err.append(diff)
        g['gradient']=g['gradient']+gram(grad)
        if j%4==0:print('cal',j,peak(),diff,round(time.time()-t,2),flush=True)
    assert np.mean(err)<.001
    save(out/(case+'_eigs.npz'),npdict(g))
    bases={k:eigen(m)[1].float() for k,m in g.items()}
    bases['random']=torch.linalg.qr(rnglike(bases['delta'],122218))[0]
    for a in bases.values():assert (a.transpose(1,2)@a-torch.eye(128,device=a.device)).abs().max()<1e-5
    bases['mean']=(avg/len(data)/128).float()[:,None,:]
    torch.save(bases,out/(case+'_bases.pt'))
    print('cal done',round(time.time()-t,2),max(err),flush=True)
def readmaps(case):
    return tuple(torch.load(out/(case+'_'+part+'.pt'),weights_only=True,map_location='cuda') for part in ['ridge','bases'])
def decompose(p,maps):
    v=p.features()
    pred=reg(maps['joint'],v)
    e=v['F7']-pred;mu=blocks(e);d=e-mu
    return v,pred,mu,d
if __name__=='__main__':
    case=sys.argv[1]
    with torch.no_grad():
        n,f=boot(case)
        if 'resume' in sys.argv[2:]:m=torch.load(out/(case+'_ridge.pt'),weights_only=True,map_location='cuda')
        else:m=fitreg(n,f,case,int(os.environ.get('FIT_B','48')))
        calib(n,f,case,m,int(os.environ.get('CAL_B','24')))
