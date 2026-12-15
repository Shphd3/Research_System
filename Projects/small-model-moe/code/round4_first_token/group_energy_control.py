from probe import *
@torch.inference_mode()
def run():
    r=Reader('qwen06');sel=json.loads((OUT/'channel_selection.json').read_text())
    test=sel['test'];rows=[[a,test[(i+1)%len(test)]]+r.tail for i,a in enumerate(test)]
    mod=r.decoder.layers[sel['layer']].mlp.down_proj
    top=pd.read_csv(OUT/'discovery_channel_rank.csv').channel.to_list()[:8]
    rng=np.random.default_rng(77234)
    data=[]
    for j in range(8):
        rand=rng.choice([i for i in range(mod.in_features) if i not in top],8,replace=False).tolist()
        for action,pos in [('subtract',0),('add',1)]:
            audit={}
            def change(m,args,out):
                x=args[0].float()
                delta=-x[:,0,top] if pos==0 else x[:,0,top]-x[:,1,top]
                actual=delta@mod.weight[:,top].float().T
                sham=delta@mod.weight[:,rand].float().T
                norm=actual.norm(dim=-1,keepdim=True)
                sham*=norm/sham.norm(dim=-1,keepdim=True).clamp_min(1e-9)
                z=out.clone();z[:,pos]=(z[:,pos].float()+sham).to(z.dtype)
                audit['rel']=(((z[:,pos].float()-out[:,pos].float()).norm(dim=-1,keepdim=True)/norm)-1).abs().max().item()
                return z
            h=mod.register_forward_hook(change)
            try:out,_=r.forward(rows)
            finally:h.remove()
            for i,row in enumerate(rows):
                data.append(dict(draw=j,action=action,position=pos,token=r.label(row[pos]),energy=float(out['proofwriter'][i,pos,1]),max_relative_norm_error=audit['rel']))
    pd.DataFrame(data).to_csv(OUT/'matched_energy_eight_channels.csv',index=False)
if __name__=='__main__':run()
