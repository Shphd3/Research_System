from probe import *
@torch.inference_mode()
def run():
    r=Reader('qwen06');ids=json.loads((OUT/'channel_selection.json').read_text())['test']
    rows=[[a,ids[(i+1)%len(ids)]]+r.tail for i,a in enumerate(ids)]
    t=len(rows[0]);std=torch.zeros((t,t),device='cuda',dtype=torch.bfloat16)
    neg=torch.finfo(std.dtype).min
    std.masked_fill_(torch.ones_like(std,dtype=torch.bool).triu(1),neg)
    blind=std.clone();blind[1,0]=neg
    groups=[(),(0,),(1,),(2,),(0,1),(1,2),(0,2),(0,1,2),tuple(range(3,14)),tuple(range(14))]
    data=[]
    for layers in groups:
        hooks=[]
        for l,block in enumerate(r.decoder.layers[:14]):
            mask=(blind if l in layers else std)[None,None].expand(len(rows),1,t,t)
            def setmask(mod,args,kw,mask=mask):
                return args,dict(kw,attention_mask=mask)
            hooks.append(block.self_attn.register_forward_pre_hook(setmask,with_kwargs=True))
        try:out,_=r.forward(rows)
        finally:
            for h in hooks:h.remove()
        for i,row in enumerate(rows):
            for j in (0,1):
                z=out['proofwriter'][i,j]
                data.append(dict(masked_layers='+'.join(map(str,layers)) or 'none',token=r.label(row[j]),partner=r.label(row[1-j]),position=j,energy=float(z[1])))
    pd.DataFrame(data).to_csv(OUT/'mask_windows.csv',index=False)
if __name__=='__main__':run()
