"""Conditional and realized gradients with identical E07 fields. No update."""
from word_task import *
def per_case(tab,b,p,random_seed,strip):
    x=tab.u.index_select(0,b['qid']).double()
    if strip:x[:,64:]=0.
    c=tab.x[b['rid']].double()
    q=x@p['Q'];k=c@p['K']
    pred=(q[:,None,:]*k).sum(2)/8
    a=pred.softmax(1);V=p['V']
    hit=F.one_hot(b['y'],32).double()
    z=None
    if random_seed:
        gen=torch.Generator(device='cuda');gen.manual_seed(random_seed)
        z=torch.randint(0,2,(len(x),32,32),device='cuda',generator=gen).double()*2-1
        h=(z*a[:,:,None]).sum(1);target=(hit[:,:,None]*z).sum(1)
        u=(h@V-target)/32
        da=((u@V.T)[:,None,:]*z).sum(2)
        gv=h[:,:,None]*u[:,None,:]
    else:
        da=(V.square().sum()*a-torch.trace(V)*hit)/32
        gv=(a.square().sum(1)[:,None,None]*V-(a*hit).sum(1)[:,None,None]*torch.eye(32,device='cuda'))/32
    ds=a*(da-(a*da).sum(1)[:,None])/8.
    gq=x[:,:,None]*((k*ds[:,:,None]).sum(1)[:,None,:])
    gk=(c*ds[:,:,None]).sum(1)[:,:,None]*q[:,None,:]
    G={b:v.flatten(1) for b,v in zip('QKV',[gq,gk,gv])}
    # Compare all individual gradients for independent parameter copies on 16 equally spaced prompts.
    ids=torch.linspace(0,len(x)-1,16,device='cuda').long()
    pp={name:y[None].repeat(16,1,1).requires_grad_() for name,y in p.items()}
    aa=(((x[ids,None]@pp['Q'])*(c[ids]@pp['K'])).sum(2)/8).softmax(1)
    y1=(aa*hit[ids]).sum(1);vv=pp['V']
    if z is None:cost=.5*(1.-2*y1*vv.diagonal(dim1=1,dim2=2).mean(1)+aa.square().sum(1)*vv.square().sum((1,2))/32.)
    else:cost=.5*((aa[:,None]@z[ids]@vv).squeeze(1)-target[ids]).square().mean(1)
    grad=torch.autograd.grad(cost.sum(),list(pp.values()))
    err=max(float((G[key][ids]-g.flatten(1)).norm()/g.norm()) for key,g in zip(pp,grad))
    assert err<1.e-9,err
    return G,err
def calc(X,Y,pr,out,meta):
    for block in ['Q','K','V','QK','QKV']:
        x=torch.cat([X[b] for b in block],1)
        y=torch.cat([Y[b] for b in block],1)
        H=x@x.T
        eig,V=torch.linalg.eigh(H)
        available=int((eig>1.e-11*eig[-1]).sum())
        assert available>0
        for cap in (2,8):
            r=min(available,cap)
            L=(y@x.T)@(V[:,-r:]/eig[-r:].sqrt()[None])
            for label,sl in zip(('both','ignore','joint'),[slice(0,24),slice(0,12),slice(12,24)]):
                w=pr[sl];w=w/w.sum()
                for mode in ['mean_grad','event']:
                    def energy(t):
                        m=t.view(24,64,-1)[sl]
                        z=m.mean(1).square().sum(1) if mode=='mean_grad' else m.square().sum(2).mean(1)
                        return float(z@w)
                    num=energy(L);den=energy(y)
                    out.append(dict(**meta,rank_limit=cap,rank=r,task=label,block=block,mode=mode,k=num/den,numer=num,denom=den,rankshare=float(eig[-r:].sum()/eig.sum())))
def run(folder):
    seed(17400)
    dst=WORK/folder;dst.mkdir()
    src=WORK/'wordsWarm1'
    out=[];errs=[]
    w=torch.tensor([1/i for i in range(1,13)]*2,dtype=torch.float64,device='cuda')
    for rep in ['span','fixed']:
        tr=Table(rep,'train');hold=Table(rep,'test')
        initial=json.load(open(src/'result.json'))
        i=next(r for r in initial['all'] if r['rep']==rep)['accepted']['row']
        state=torch.load(src/rep/'accepted.pt',map_location='cuda',weights_only=False)
        p={n:v[i].double() for n,v in state['model'].items()}
        fitted=tr.panel(17401,128,0);exam=hold.panel(17402,0,64)
        for jr in range(5):
            X,e=per_case(tr,fitted,p,17411+jr if jr else 0,False);errs.append(e)
            for strip in (False,True):
                Y,e=per_case(hold,exam,p,17431+jr if jr else 0,strip);errs.append(e)
                calc(X,Y,w,out,dict(rep=rep,draw=jr,drop=strip))
    fcsv(dst/'overlap.csv',out)
    dump(dst/'checked.json',dict(maxerror=max(errs),checks=len(errs)*16,device=torch.cuda.get_device_name(),code=sha(Path(__file__))))
if __name__=='__main__':run(sys.argv[1])
