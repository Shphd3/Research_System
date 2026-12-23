"""Post hoc. Give L8 and L9 the same K8,F8 and per-row TV. No fitted labels."""
from function23 import *
def rerun(n,s,ds):
    old=np.load(Z/f'read{s}_web.npz');archive=np.load(Z/f'full{s}.npz')
    vals=collections.defaultdict(list);start=time.monotonic();worst=0
    def keep(name,x):vals[name].append(x.cpu().numpy())
    for ix,b in enumerate(gpu(pages()).split(32)):
        p=Replay(n,b[:,:128]);k,F8=p.mem[8];v=rep(torch.cat([p.v[0],F8],-1))
        my,ps=ds[7];center=raw(p,8)-my[None,:,None,:]
        parts=rot(p,center.unsqueeze(0)@ps[:,None,:,:,:])
        if not ix:
            for h in range(4):
                for j in range(4):
                    U=archive[f'7_{h}_U'][:,archive[f'7_{h}_group']==j]
                    # Reconstruct independently using paired basis vectors.
                    alt=center[:,h].double()@torch.tensor(U,device='cuda',dtype=torch.float64)
                    alt=alt@torch.tensor(U.T,device='cuda',dtype=torch.float64)
                    assert (rot(p,alt[:,None])[:,0]-parts[j,:,h]).abs().max()<1.e-4
        flows={};mask=p.m[8]
        for t in (8,9):
            q=p.q[t]
            sc=(q@rep(k).transpose(-1,-2))/math.sqrt(128)
            prob=sc.masked_fill(~mask,-torch.inf).softmax(-1)
            dx=[(q@rep(m).transpose(-1,-2))/math.sqrt(128) for m in parts]
            tv=torch.stack([totalvar(prob,(sc-z).masked_fill(~mask,-torch.inf).softmax(-1)) for z in dx]).amin(0)
            flows[t]=(sc,prob,dx,tv)
        goal=torch.minimum(flows[8][3],flows[9][3])
        keep('tv',goal[:,:,-32:].mean(1))
        # Invalid positions are masked. Target IDs only enter measurement after attention.
        same=(b[:,97:,None]==b[:,None,:128])&mask[None,-32:]
        keep('repeat',same.any(-1))
        for t in (8,9):
            sc,prob,dx,tv=flows[t]
            def evaluate(d,g):
                alt,al=fit_tv(sc,dx[d],mask,prob,g)
                assert (totalvar(alt,prob)-g).abs().max()<3.e-5
                delta=(alt-prob)@v
                out=apply(p,t,(k,F8),delta)
                nll=-n.head(n.nf(out[:,-32:])).log_softmax(-1).gather(-1,b[:,-32:,None]).squeeze(-1)
                return nll,alt
            pm=(prob[:,:,-32:]*same[:,None]).sum(-1).mean(1)
            keep(str(t)+'_refmass',pm)
            for d in [0,2,3,4]:
                g=GROUPS[d]
                if not ix:
                    control,_=evaluate(d,tv)
                    err=abs(control.cpu().numpy()-old[f'{t}_{g}'][:len(b)]).max()
                    worst=max(err,worst);assert err<1e-4,err
                nll,alt=evaluate(d,goal)
                keep(f'{t}_{g}',nll)
                keep(f'{t}_{g}_drop',pm-(alt[:,:,-32:]*same[:,None]).sum(-1).mean(1))
        if not ix:
            alt=b[:,:128].clone();alt[:,97:]=(alt[:,97:]+731)%50000
            p2=Replay(n,alt)
            assert torch.equal(p2.q[9][:,:,:97],p.q[9][:,:,:97]) and torch.equal(p2.mem[8][0][:,:,:97],k[:,:,:97])
        del p
        if not ix%4:print(s,ix,time.monotonic()-start,flush=True)
    print('old TV exact recheck max',worst)
    save(Z/f'path{s}.npz',{k:np.concatenate(a) for k,a in vals.items()})
if __name__=='__main__':
    init();install()
    for s in (6000,3000):
        setup(122323);n,fn=load('full',s);rerun(n,s,directions(s));del n,fn;gc.collect();torch.cuda.empty_cache()
