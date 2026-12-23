"""Independent construction on the eight pilot documents only. Reuse original causal forward, not the suffix runner."""
from replay import boot,gpu,unit_rms,torch,os,Path,np
O=Path(os.environ['TW_OUT'])
def verify(step):
    n,f=boot('base-'+str(step))
    ref=dict(np.load(O/f'{step}_pilot.npz'))
    text=gpu(np.load(O/'pilot.npz')['ids']);X=text[:,:-1];Y=text[:,-32:];b,t=X.shape
    g=f.__globals__;g['last']=torch.full((b,),t-1,device=X.device,dtype=torch.long)
    orig=g['_flex_attn_compiled']
    def heads(v):return v.view(b,t,4,128).transpose(1,2)
    for name in ('A','B','C','D','D6','Drop'):
        states=[];raw=[];count=[];written=[]
        def capture(z):
            states.append(z);return unit_rms(z)
        def seen(_,inp,res):
            raw.append(res)
        def flex(q,k,v,score_mod,block_mask,enable_gqa):
            i=len(count);count.append(i)
            if i==6 and name!='A':
                assert len(raw)==4 and len(states)==7
                # Recompute with V7 weights, shaping the early state before any real L6 output exists.
                old=states[-1]; level=6 if name in ('B','C') else 7
                sources=states+([old] if name in ('D','D6') else [])
                z=old+n.tokmix_alpha_attn[level]*n.tok_mixer_attn(level,[unit_rms(h) for h in sources])
                x=n.n1[level](z)
                key=n.kn_b[2](heads(n.body_wk[2](x)));l,r=key.chunk(2,-1)
                key=key*n.cos[:,:,:t]+torch.cat([-r,l],-1)*n.sin[:,:,:t]
                vals=torch.stack([heads(w) for w in raw]+[heads(n.body_wv[2](x))],-1)
                w=n.slot_gates[3](x).reshape(b,t,4,5).transpose(1,2).softmax(-1)
                fused=(vals*w.unsqueeze(-2)).sum(-1)
                written.extend([key,torch.cat([heads(raw[0]),fused],dim=-1)])
            if name!='A' and i>=(6 if name in ('C','D6') else 7):k,v=written
            return orig(q,k,v,score_mod,block_mask,enable_gqa)
        hooks=[mod.register_forward_hook(seen) for mod in [n.attn0_wv,*n.body_wv]]
        try:
            g.update(_flex_attn_compiled=flex,unit_rms=capture)
            h=f(n,X)[7][:,-32:]
        finally:
            for hook in hooks:hook.remove()
            g.update(_flex_attn_compiled=orig,unit_rms=unit_rms)
        logp=n.head(n.nf(h)).log_softmax(-1)
        err=np.abs((-logp.gather(-1,Y[...,None]).squeeze(-1)).cpu().numpy()-ref[name])
        print(step,name,'mae',err.mean(),'max',err.max(),flush=True)
        assert err.mean()<.0001
if __name__=='__main__':
    with torch.no_grad():
        for s in (15259,30518):verify(s)
