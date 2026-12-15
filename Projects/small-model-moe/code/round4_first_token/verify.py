"""Multi-channel ablation and exact-prefix repetition checks on untouched vocabulary."""
from probe import *
@torch.inference_mode()
def run():
    r=Reader('qwen06');pick=json.loads((OUT/'channel_selection.json').read_text());l=pick['layer']
    mlp=r.decoder.layers[l].mlp;test=pick['test'];m=len(test)
    a=torch.tensor(test,device='cuda');b=a.roll(-1)
    ids=[[x,y]+r.tail for x,y in zip(a.tolist(),b.tolist())]
    order=pd.read_csv(OUT/'discovery_channel_rank.csv').channel.to_numpy()
    rng=np.random.default_rng(1130048);results=[]
    groups=[(size,'top',0,order[:size]) for size in (1,4,8)]+[(size,'random',draw,rng.choice(order[8:],size,replace=False)) for size in (1,4,8) for draw in range(8)]
    for size,kind,draw,channels in [(0,'native',0,[])]+groups:
        for act in (['native'] if not size else ['zero','copy']):
            def patch(mod,args):
                x=args[0].clone()
                if act=='zero':x[:,0,channels]=0
                elif act=='copy':x[:,1,channels]=x[:,0,channels]
                return (x,)
            h=mlp.down_proj.register_forward_pre_hook(patch)
            try:out,_=r.forward(ids)
            finally:h.remove()
            for i in range(m):
                for j in (0,1):
                    v=out['proofwriter'][i,j]
                    results.append(dict(size=size,group=kind,draw=draw,action=act,pos=j,token=r.label(ids[i][j]),partner=r.label(ids[i][1-j]),energy=float(v[1]),total=float(v[2])))
    pd.DataFrame(results).to_csv(OUT/'channel_groups.csv',index=False)
    types={'AAAAA':[a,a,a,a,a],'AAAAB':[a,a,a,a,b],'BAAAA':[b,a,a,a,a],'ABABA':[a,b,a,b,a]}
    data=[];mu,v=r.basis['proofwriter']
    for kind,cols in types.items():
        h={}
        def read(mod,args,out):h['x']=fst(out)[:,:5].float()
        hook=r.decoder.layers[r.L].register_forward_hook(read)
        seq=torch.stack(cols,dim=-1)
        try:r.decoder(input_ids=torch.cat((seq,torch.tensor(r.tail,device='cuda')[None].expand(m,-1)),dim=1),use_cache=False)
        finally:hook.remove()
        z=((h['x']-mu)@v).square().cpu().numpy()
        for i in range(m):
            for j in range(5):
                data.append(dict(condition=kind,a=r.label(test[i]),b=r.label(test[(i+1)%m]),position=j,token=r.label(int(seq[i,j])),energy=float(z[i,j])))
    pd.DataFrame(data).to_csv(OUT/'prefix_repetition.csv',index=False)
if __name__=='__main__':run()
