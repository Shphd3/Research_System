from probe import Reader,OUT,torch,np,json,pd
@torch.inference_mode()
def run():
    r=Reader('qwen06')
    selection=json.loads((OUT/'block_selection.json').read_text());l=selection['layer'];assert selection['module']=='mlp'
    layer=r.decoder.layers[l].mlp
    fit=selection['fit_tokens'];test=selection['test_tokens'];pool=fit+test
    prev=[fit[(i+1)%len(fit)] for i in range(len(fit))]+[test[(i+1)%len(test)] for i in range(len(test))]
    rows=[[a,b]+r.tail for a,b in zip(pool,prev)]
    data={}
    def save(m,args):data['active']=args[0][:,:2].float().clone()
    h=layer.down_proj.register_forward_pre_hook(save)
    try:base,_=r.forward(rows)
    finally:h.remove()
    active=data['active']
    v=r.basis['proofwriter'][1];weight=layer.down_proj.weight.float();coeff=v@weight
    writes=active*coeff
    avg=writes[:len(fit),0].mean(0);rank=avg.abs().argsort(descending=True)
    top=int(rank[0]);rng=np.random.default_rng(113004)
    ctrl=rng.choice([i for i in range(len(avg)) if i!=top],8,replace=False).tolist()
    pd.DataFrame(dict(channel=rank.cpu().tolist(),mean_signed_projection=avg[rank].cpu().tolist())).to_csv(OUT/'discovery_channel_rank.csv',index=False)
    result=[]
    jobs=[('native',top),('zero',top),('copy',top)]+[(k,j) for j in ctrl for k in ('zero','copy','matched_subtract','matched_add')]
    tests=rows[len(fit):]
    for kind,idx in jobs:
        def patch(m,args):
            x=args[0].clone()
            if kind=='zero':x[:,0,idx]=0
            elif kind=='copy':x[:,1,idx]=x[:,0,idx]
            elif kind.startswith('matched'):
                a=x[:,0,top].float()
                target=0 if kind=='matched_subtract' else 1
                delta=-a if target==0 else a-x[:,1,top].float()
                scale=weight[:,top].norm()/weight[:,idx].norm()
                x[:,target,idx]=(x[:,target,idx].float()+scale*delta).to(x.dtype)
            return (x,)
        h=layer.down_proj.register_forward_pre_hook(patch)
        try:outputs,_=r.forward(tests)
        finally:h.remove()
        for pos in (0,1):
            for i,(a,b,*_) in enumerate(tests):
                z=outputs['proofwriter'][i,pos];w=writes[len(fit)+i,pos]
                result.append(dict(mode=kind,channel=idx,pos=pos,token=r.label([a,b][pos]),partner=r.label([b,a][pos]),projection=float(z[0]),energy=float(z[1]),total=float(z[2]),native_channel_activation=float(active[len(fit)+i,pos,top]),native_channel_write=float(w[top]),native_mlp_write=float(w.sum())))
    pd.DataFrame(result).to_csv(OUT/'heldout_channel_interventions.csv',index=False)
    (OUT/'channel_selection.json').write_text(json.dumps(dict(layer=l,channel=top,random_controls=ctrl,fit=fit,test=test,d_model=weight.shape[0],intermediate=weight.shape[1])))
if __name__=='__main__':run()
