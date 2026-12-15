"""Measured two-choice score Jacobian, the exact fitted public Fisher, and deterministic local restoration."""
from cards_data import *
def apply(e,h,changed):
    p=e.zero(1)
    p.update(changed)
    return e.forward(h,p)[0]
def kl(e,h,ii,d):
    with torch.no_grad():
        z=apply(e,h,d).double()
        a=e.true_logit[ii].double()
        yy=a.sigmoid()
        return (F.softplus(z)-F.softplus(a)-yy*(z-a)).mean().item()
def basis(Fmat):
    K=Fmat@Fmat.T
    s,V=torch.linalg.eigh(K)
    a=s>s[-1]*1.e-11
    w=(V[:,a]/s[a].sqrt()[None]).T
    return s[a].flip(0),(w@Fmat).flip(0)
def run(out,radius):
    d=WORK/out;d.mkdir()
    seed(419)
    e=engine('cards1')
    base=e.ids['train'];rows=e.fields
    # One Jacobian per prompt. No ground truth labels appear in the differentiated score.
    cache={b:[] for b in 'QKV'}
    for i in range(0,len(base),8):
        idx=base[i:i+8];n=len(idx)
        p={b:y.requires_grad_() for b,y in e.zero(n).items()}
        logits=e.forward(e.stow(idx),p)
        gg=torch.autograd.grad(logits.diagonal().sum(),list(p.values()))
        for b,x in zip(p,gg):cache[b].append(x.flatten(1))
    J={k:torch.cat(v).double() for k,v in cache.items()}
    ii=base[rows['kind'][base]==0];jj=base[rows['kind'][base]>0]
    hold=e.ids['test'];evalix=hold[rows['kind'][hold]>0]
    C=e.stow(ii);T=e.stow(evalix);test_c=hold[rows['kind'][hold]==0]
    c2=e.stow(test_c)
    weight=e.true_logit.double().sigmoid()
    init=e.ds['logit'].double().sigmoid()
    ce=weight*(1-weight);err=init-weight
    signed=rows['z'].double()
    assert len(ii)==128 and len(jj)==256 and err[ii].abs().max().item()==0
    rec=[];shares=[];cross=[];spectra=[];audit=[]
    for block in ['Q','K','V','QK','QKV']:
        M=torch.cat([J[b] for b in block],1)
        F0=M[ii]*torch.sqrt(ce[ii,None]/len(ii))
        ev,U=basis(F0)
        baseG=err[jj,None]*M[jj];vec=baseG.mean(0)
        unit=-vec/vec.norm();share=(U@unit)**2
        eigmax=ev[0].item();eta=.5/eigmax
        D=ce[jj]+err[jj].square()
        lossnorm=(D*M[jj].square().sum(1)).sum()
        energy=(D[:,None]*(M[jj]@U.T).square()).sum(0)/lossnorm
        assert share.sum()<1.0001 and energy.sum()<1.0001
        for j,(v,a,b) in enumerate(zip(ev.tolist(),share.tolist(),energy.tolist())):
            spectra.append(dict(block=block,rank=j+1,eigenvalue=v,write=a,loss=b))
        for k in [2,4,8,16,32,len(ev)]:
            shares.append(dict(block=block,rank=k,n=len(ev),eta=eta,top=eigmax,gradNorm=vec.norm().item(),
                direction_share=share[:k].sum().item(),loss_share=energy[:k].sum().item(),k_value=1.-share[:k].sum().item()))
        meanJac=[];dy=[]
        for j in range(1,9):
            s=rows['group'][jj]==j
            M0=M[jj][s]*signed[jj][s,None]
            dy.append(M0);meanJac.append(M0.mean(0))
        for j in range(8):
            a=meanJac[j]
            for k,z in enumerate(dy):
                R=z@a/a.square().sum();cross.append(dict(block=block,target=j+1,source=k+1,mean=R.mean().item(),mean_square=R.square().mean().item(),sd=R.std().item()))
        sizes=[J[z].shape[1] for z in block]
        p={z:piece.view(1,32,-1).float() for z,piece in zip(block,(unit*radius).split(sizes))}
        orig=e.zero(1);initkl=kl(e,T,evalix,orig)
        for t in range(65):
            v=torch.cat([p[b].flatten() for b in p]).double()/radius
            pred=1.-(share*(1.-(1.-eta*ev)**t)).sum().item()
            keep=(v@unit).item()
            if t in (0,1,2,4,8,16,32,64):
                rec.append(dict(block=block,step=t,eta=eta,keep=keep,predict=pred,absolute_error=abs(keep-pred),
                    asymptote=1.-share.sum().item(),identity8=1.-share[:8].sum().item(),origin_loss=initkl,hold=kl(e,T,evalix,p),
                    common=kl(e,C,ii,p),common_test=kl(e,c2,test_c,p),norm=v.norm().item()))
            if t==64:break
            p={b:v.detach().requires_grad_() for b,v in p.items()}
            z=apply(e,C,p)
            # Double precision residual around the cached initial output, with no label draws.
            dz=(z.double().sigmoid()-weight[ii])/len(ii)
            grad=torch.autograd.grad(z,list(p.values()),grad_outputs=dz.float())
            p={b:y.detach()-eta*g for (b,y),g in zip(p.items(),grad)}
        note(block,'rank',len(ev),'pred and real',pred,keep,'eta',eta)
    for name,arr in [('retention',rec),('overlap',shares),('rho',cross),('spectrum',spectra)]:fcsv(d/(name+'.csv'),arr)
    np.savez_compressed(d/'jacobian.npz',**{b:y.float().cpu().numpy() for b,y in J.items()})
    dump(d/'complete.json',dict(source=sha(Path(__file__)),radius=radius,public_count=len(ii),device=torch.cuda.get_device_name(),maximum_error=max(x['absolute_error'] for x in rec)))
if __name__=='__main__':run(sys.argv[1],float(sys.argv[2]))
