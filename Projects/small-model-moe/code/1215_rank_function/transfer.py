"""Temporary, exact answer-loss counterfactual. No saved model or optimizer update."""
from cases import *
from world import World,ANSWER
from tiny import LM
from split import basis
torch.set_num_threads(3)
rows=[]
info=json.loads((RUN/'town.json').read_text())
for seed in range(12151,12155):
    w=World(seed,'cpu');m=LM()
    path=ROOT/'syn-r2'/('seed'+str(seed))/'o_dense_S_plain_0.001/final.pt'
    assert info[str(seed)]['sha']==sha(path)
    m.load_state_dict(torch.load(path,weights_only=False,map_location='cpu')['model'])
    m.eval().double()
    def loss():
        logits=m(w.bank[:,:ANSWER+1])[:,ANSWER]
        return F.cross_entropy(logits,w.bank[:,ANSWER+1],reduction='none').view(192,4)[:,:3].mean(1)
    init=loss()
    layers=[getattr(m.layers[1],b) for b in 'qkvo']
    ws=[l.weight for l in layers]
    bases=[basis(p.float())for p in ws]
    for t in range(12):
        src=w.reg[w.reg//16!=t];reg=w.reg[w.reg//16==t];rare=w.rare[w.rare//16==t]
        gs=torch.autograd.grad(init[src].mean(),ws,retain_graph=True)
        for b,l,g,(u,s,v) in zip('qkvo',layers,gs,bases):
            for mode in ['full','F','E','S','T','RND']:
                direction=g
                if mode!='full':
                    idx=info[str(seed)]['blocks'][b][mode]
                    a=u[:,idx].double();c=v[:,idx].double()
                    direction=(a*((g@c)*a).sum(0))@c.T
                with torch.no_grad():
                    xs=[]
                    for dist in [.001,.0005]:
                        delta=direction*(dist/direction.norm())
                        handle=l.register_forward_hook(hook(delta,'delete',0))
                        try:effect=loss()-init
                        finally:handle.remove()
                        assert torch.isfinite(effect).all()
                        xs.append(effect)
                        rows.append(dict(seed=seed,town0=t,block=b.upper(),mode=mode,norm=dist,src_size=len(src),src=effect[src].mean().item(),nreg=len(reg),nexc=len(rare),ordinary=effect[reg].mean().item(),exception=effect[rare].mean().item(),n_harmed=(effect[rare]>0).sum().item(),n_helped=(effect[rare]<0).sum().item()))
    assert torch.equal(loss().detach(),init.detach())
    print(seed,'completed')
write(OUT/'transfer.csv',rows)
