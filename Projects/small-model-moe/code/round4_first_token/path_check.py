from probe import *
@torch.inference_mode()
def run():
    r=Reader('qwen06');sel=json.loads((OUT/'channel_selection.json').read_text())
    test=sel['test'];rows=[[a,test[(i+1)%len(test)]]+r.tail for i,a in enumerate(test)]
    rank=pd.read_csv(OUT/'discovery_channel_rank.csv').channel.to_numpy()
    mlp=r.decoder.layers[sel['layer']].mlp.down_proj
    t=len(rows[0]);mask=torch.zeros((t,t),device='cuda',dtype=torch.bfloat16)
    mask.masked_fill_(torch.ones_like(mask,dtype=torch.bool).triu(1),torch.finfo(mask.dtype).min)
    mask[1,0]=torch.finfo(mask.dtype).min
    mask=mask[None,None].expand(len(rows),1,t,t);rng=np.random.default_rng(77237)
    data=[]
    cases=[('ordinary',[],[]),('block_L0',[0],[]),('block_L1_to_L13',list(range(1,14)),[]),('block_L0_mute_top8',[0],rank[:8].tolist())]
    cases.extend(('block_L0_mute_random8_'+str(j),[0],rng.choice(rank[8:],8,replace=False).tolist()) for j in range(8))
    for tag,layers,off in cases:
        hooks=[];cache={}
        for l in layers:
            def no_prev(m,args,kwargs):return args,dict(kwargs,attention_mask=mask)
            hooks.append(r.decoder.layers[l].self_attn.register_forward_pre_hook(no_prev,with_kwargs=True))
        def mute(m,args):
            x=args[0].clone()
            if off:x[:,1,off]=0
            coeff=r.basis['proofwriter'][1]@mlp.weight[:,rank[:8].tolist()].float()
            cache['signal']=x[:,1,rank[:8].tolist()].float()@coeff
            return (x,)
        hooks.append(mlp.register_forward_pre_hook(mute))
        try:out,_=r.forward(rows)
        finally:
            for h in hooks:h.remove()
        for i,row in enumerate(rows):
            data.append(dict(condition=tag,token=r.label(row[1]),partner=r.label(row[0]),energy=float(out['proofwriter'][i,1,1]),top8_signed_write=float(cache['signal'][i])))
    pd.DataFrame(data).to_csv(OUT/'path_check.csv',index=False)
if __name__=='__main__':run()
