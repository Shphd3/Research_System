from runner21 import *
init();n,f=load('base',61036)
for i,b in enumerate(Tasks('real').batches()):
    ref=f(n,b.x)
    alt=torch.where(torch.arange(b.x.size(1),device='cuda')[None,:]>b.end[:,None],(b.x+811)%50000,b.x)
    h=f(n,alt)
    delta=(h-ref).abs().amax(-1)
    pd=delta[b.ii,b.end]
    print('batch',i,b.x.shape,pd.max(),(pd>1.e-4).sum(),(pd>1.e-6).sum(),pd.median(),flush=True)
    if pd.max()>1e-4:
        ix=pd.argmax().item()
        print('at row',ix,'target',b.end[ix].item(),b.ei[ix],b.score(n,h)[ix],b.score(n,ref)[ix])
        p=Replay(n,b.x);r=Replay(n,alt)
        for t in range(10):
            def details(z):
                x,s,vs,k,ff=z.snap[t]
                u=z.u[t]
                y=(probe.native_sdpa if t else probe.softcap_sdpa)(z.q[t],z.mem[t][0],torch.cat([z.v[0],z.mem[t][1]],-1) if t else z.v[0],z.m[t])
                x=x+z.project(t,u,y)
                zz=x if not t else x+n.tokmix_alpha_ffn[t]*n.tok_mixer_ffn(t,s)
                xf=n.n2[t](zz)
                vals=n.ffn.gates[t](xf.flatten(0,1)).sigmoid().view(*xf.shape[:2],-1)
                vals,idxs=(vals+n.ffn.expert_bias).topk(4,-1)
                return x,xf,idxs,vals
            x,u,idxs,v=details(p)
            xr,ur,idr,vr=details(r)
            m=(torch.arange(b.x.shape[1],device='cuda')[None,:]<=b.end[:,None])
            z=(idxs[:,:,:3].sort(-1).values!=idr[:,:,:3].sort(-1).values).any(-1)&m
            print(t,'prev',float((p.snap[t][0]-r.snap[t][0])[m].abs().max()),'attn',float((x-xr)[m].abs().max()),'ffnin',float((u-ur)[m].abs().max()),'switch',int(z.sum()), 'gaps', (v[...,2]-v[...,3])[z][:5])
        break
