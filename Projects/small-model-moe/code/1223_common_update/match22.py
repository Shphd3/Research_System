from inventory22 import *
def match(n,f,step):
    ref=np.load(W/f'depth{step}.npz')
    record=collections.defaultdict(list)
    for i,b in enumerate(gpu(np.load(W/'pages.npy')).split(32)):
        p=Replay(n,b[:,:128])
        if not i:guard(n,f,p,gpu([96]*len(b)))
        for a in (1,4,7):
            t=a+2;j=a+1
            k=p.mem[t][0];fa=p.mem[a][1];fb=p.mem[j][1];g=p.g[j]
            dx=fa+g*(p.v[j]-fa)-fb;dy=g*(p.v[a]-p.v[j])
            l=dx.norm(dim=-1,keepdim=True);s=dy.norm(dim=-1,keepdim=True)
            joint=torch.minimum(l,s)
            u=dx*(joint/l.clamp_min(1e-9));v=dy*(joint/s.clamp_min(1e-9))
            assert (u.norm(dim=-1)-v.norm(dim=-1)).abs().max()<1e-5
            for tag,z in [('hist',u),('value',v)]:
                h=p.suffix({t:(k,fb+z)})
                loss=-n.head(n.nf(h[:,-32:])).log_softmax(-1).gather(-1,b[:,-32:,None]).squeeze(-1)
                record[str(a)+tag].append(loss.cpu().numpy())
            for tag,z in [('lh',l),('lv',s),('lmin',joint)]:record[str(a)+tag].append(z.mean((1,2,3)).cpu().numpy())
        del p
    save(W/f'match{step}.npz',{k:np.concatenate(v) for k,v in record.items()})
def collect():
    out=[]
    for step in [6000,3000]:
        ref=np.load(W/f'depth{step}.npz')
        z=np.load(W/f'match{step}.npz')
        for a in '147':
            h,v=[(z[a+k].astype(float)-ref[a+'Fb']).mean(1) for k in ['hist','value']]
            for tag,r in [('hist',h),('value',v),('hist-value',h-v),('mag_hist',z[a+'lh']),('mag_value',z[a+'lv']),('mag_match',z[a+'lmin'])]:
                out.append(dict(step=step,stage=a,tag=tag,**stats(r)))
    csvout('depth_match',out)
def hidden(n,f,arm,step):
    x=gpu(np.load(J/'bag_base_061036_m32_native.npz')['ids'])
    z=collections.defaultdict(list);rng=prior();out=[]
    for part in x.split(128):
        p=Replay(n,part)
        for t in p.v:z[t].append(p.true if t==9 else p.snap[t+1][0])
        del p
    for t,mat in z.items():
        h=torch.cat(mat).double();assert h.shape==(512,20,384)
        for d in range(5):
            idx=dict(rng.assignments(32,20,1223090+d))['subject'][:,::20]//20
            a=h[idx].reshape(64,160,384)
            for form,b in [('raw',a),('center',a-a.mean(1,keepdims=True))]:
                w,v=torch.linalg.eigh(b@b.mT)
                dirs=b.mT@v[:,:,-8:]/w[:,-8:].sqrt()[:,None]
                assert (dirs.mT@dirs-torch.eye(8,device='cuda')).abs().max()<1e-6
                u=dirs.reshape(16,4,384,8)
                g=(u[:,None].mT@u[None].roll(2,1)).square().sum((-2,-1)).mean(2).cpu().numpy()/8
                ix=np.arange(16);p0=(ix[:,None]//4==ix[None,:]//4)
                out.append(dict(step=step,kind='X',t=t,draw=d,form=form,same=np.diag(g).mean(),other=g[~p0].mean(),inband=g[p0&~np.eye(16,dtype=bool)].mean()))
    csvout('hidden'+str(step),out)
if __name__=='__main__':
    init()
    for arm,step in arms[::-1]:
        new=not (E/f'hidden{step}.csv').exists()
        extra=step in [3000,6000] and not (W/f'match{step}.npz').exists()
        if new or extra:
            n,f=load(arm,step)
            if extra:match(n,f,step)
            if new:hidden(n,f,arm,step)
            del n,f;gc.collect()
    collect()
