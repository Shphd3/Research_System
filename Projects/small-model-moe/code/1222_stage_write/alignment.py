"""H19. Frozen L9 suffix only. Reattach either value stream to its displaced key."""
from run19 import *
from replay import tok
@torch.no_grad()
def run(n,a,raw,case):
    x=a[:,:128];assert a.shape[1]==129
    p=Panel(n,x)
    I=slice(-32,None)
    q=p.q[9][:,:,I];m=p.m[9][I];assert m[:,:64].all()
    v=p.mem[0][1];f=p.mem[9][1]
    y=a[:,-32:,None]
    xx,s,*_=p.snap[9];s=[h[:,I] for h in s]
    def evaluate(r):
        z=xx[:,I]+p.project(9,p.u[9][:,I],r)
        u=z+n.tokmix_alpha_ffn[9]*n.tok_mixer_ffn(9,s)
        h=z+n.ffn(n.n2[9](u),9,n.shared_stage_map[9])
        return n.head(n.nf(h)).log_softmax(-1)
    def read(k,v,f):return native_sdpa(q,k,torch.cat((v,f),-1),m)
    ref=n.head(n.nf(p.true[:,I])).log_softmax(-1)
    def loss(log):return -log.gather(-1,y).squeeze(-1)
    assert (loss(ref)-raw['ref']).abs().mean()<1.e-4
    shift=lambda w:torch.cat((w[:,:,:64].roll(1,2),w[:,:,64:]),2)
    assert n.swa_window==256
    d={};errs=[]
    for tag,key,plain,wrong in [('K7',p.mem[9][0],'ref','n_nativeShift9_K'),('K9star',p.star[9][0],'n_late9_K','n_shift9_K')]:
        base=read(key,v,f);alt=shift(key)
        for label,k,v1,f1 in [('base',key,v,f),('wrong',alt,v,f),('fixV0',alt,shift(v),f),('fixF',alt,v,shift(f)),('fixBoth',alt,shift(v),shift(f))]:
            r=read(k,v1,f1);pr=evaluate(r);u=tag+'_'+label
            d[u]=loss(pr);d['kl_'+u]=(ref.exp()*(ref-pr)).sum(-1)
            if label in ['base','fixBoth','wrong']:
                err=(d[u]-raw[wrong if label=='wrong' else plain]).abs().mean().item()
                assert err<1.e-4,err
                errs.append(err)
            if label=='fixBoth':
                err=rel(r,base).max().item()
                assert err<1.e-5,err
                errs.append(err)
        if case is not None:
            j=case
            swap=torch.arange(128,device=x.device);swap[31]=32;swap[32]=31
            for label,v1,f1 in [('base',v,f),('swapV0',v[:,:,swap],f),('swapF',v,f[:,:,swap]),('swapBoth',v[:,:,swap],f[:,:,swap])]:
                z=evaluate(read(key,v1,f1))[j,19]
                print('case',tag,label,'p',z[y[j,19,0]].exp().item(),'top',repr(tok.decode([z.argmax().item()])),flush=True)
            w=(q[j,:,19:20]@rep(key)[j].transpose(-2,-1)/math.sqrt(128)).masked_fill(~m[19],-torch.inf).softmax(-1)
            print('weights',tag,'31,32',w[:,0,31:33].cpu().tolist(),flush=True)
    return npdict(d),max(errs)
if __name__=='__main__':
    n,_=boot('base-61036')
    for name in ['pilot','main','hold']:
        dest=O/(name+'_align.npz');assert not dest.exists()
        a=gpu(np.load(O/(name+'.npz'))['ids'])
        with np.load(O/(name+'_raw.npz')) as raw:
            orig={key:torch.as_tensor(raw[key],device=a.device) for key in ('ref','n_late9_K','n_shift9_K','n_nativeShift9_K')}
        out=[];errors=[]
        for i in range(0,len(a),24):
            s=slice(i,i+24)
            d,e=run(n,a[s],{key:v[s] for key,v in orig.items()},186-i if name=='hold' and i<=186<i+24 else None)
            out.append(d);errors.append(e)
        merge(dest,out);print('complete',name,'max verification error',max(errors),'peak GB',torch.cuda.max_memory_allocated()/1e9,flush=True)
