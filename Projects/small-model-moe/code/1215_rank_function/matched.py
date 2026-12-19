"""Exact matched-world and source-town control for the post hoc conflict test."""
from cases import *
from tiny import LM
from world import World,ANSWER,IDX,TOOLS,JOBS,TOWNS
torch.set_num_threads(3)
out=[];matches=[]
for seed in range(12151,12155):
    w=World(seed,'cpu');rng=np.random.default_rng(seed+7845)
    path=ROOT/'syn-r2'/('seed'+str(seed))/'o_dense_S_plain_0.001/final.pt'
    m=LM();m.load_state_dict(torch.load(path,weights_only=False,map_location='cpu')['model'])
    m.double().eval()
    layers=[getattr(m.layers[1],b)for b in 'qkvo']
    ids=w.bank[:,:ANSWER+1].reshape(192,4,-1)[:,:3].contiguous()
    ans=w.bank[:,ANSWER+1].view(192,4)[:,:3]
    grads=torch.zeros(192,4,96,96,dtype=torch.double)
    for z in w.reg:
        loss=F.cross_entropy(m(ids[z])[:,ANSWER],ans[z])
        grads[z]=torch.stack(torch.autograd.grad(loss,[l.weight for l in layers]))
    with torch.no_grad():
        subset=ids[w.rare].flatten(0,1);label=ans[w.rare]
        orig=m(subset)[:,ANSWER].view(42,3,-1)
        ce=lambda x:-F.log_softmax(x,-1).gather(2,label[:,:,None]).squeeze(-1)
        default=torch.tensor([IDX[TOOLS[r%16]]for r in w.rare])
        rest=torch.tensor([[IDX[k] for k in TOOLS if IDX[k]!=default[j] and IDX[k]!=label[j,0]]for j in range(42)])
        for n in range(9):
            gs=[]
            for z in w.rare:
                q=w.reg[w.reg%16==z%16]
                refs=q if n==0 else np.array([rng.choice(w.reg[(w.reg//16==x//16)&(w.reg%16!=z%16)&(w.reg%16!=w.answers[z])])for x in q])
                assert len(refs)==len(q) and np.all(refs//16==q//16) and not np.any(refs//16==z//16)
                gs.append(grads[refs].sum(0))
                matches.append(dict(seed=seed,target=int(z),draw=n,refs=[int(i)for i in refs]))
            step=torch.stack(gs);step*=.001/step.norm(dim=(-1,-2),keepdim=True)
            for j,(b,layer) in enumerate(zip('QKVO',layers)):
                def fn(module,x,h):
                    return h-torch.bmm(x[0],step[:,j].repeat_interleave(3,0).transpose(1,2))
                handle=layer.register_forward_hook(fn)
                try:new=m(subset)[:,ANSWER].view_as(orig)
                finally:handle.remove()
                dl=ce(new)-ce(orig)
                ds=new-orig
                default_gain=ds.gather(2,default[:,None,None].expand(-1,3,1)).squeeze(2)
                gap=default_gain-ds.gather(2,label[:,:,None]).squeeze(-1)
                versus=default_gain-ds.gather(2,rest[:,None,:].expand(-1,3,-1)).mean(-1)
                for h,z in enumerate(w.rare):
                    for t in range(3):
                        out.append(dict(seed=seed,town=TOWNS[z//16],job=JOBS[z%16],template=t,block=b,draw=n,source_rules=len(matches[-42+h]['refs']),correct=int(orig[h,t].argmax()==label[h,t]),delta=float(dl[h,t]),default_vs_truth=float(gap[h,t]),default_vs_others=float(versus[h,t]),flip=int(new[h,t].argmax()!=orig[h,t].argmax())))
        assert torch.equal(orig,m(subset)[:,ANSWER].view_as(orig))
    print('done',seed)
def key(r):return tuple(str(r[k])for k in ['seed','town','job','template','block'])
ref={key(r):float(r['delta'])for r in csv.DictReader((OUT/'defaults.csv').open(encoding='utf-8-sig'))if r['source']=='same_job'}
assert max(abs(ref[key(r)]-r['delta'])for r in out if r['draw']==0)<1e-10
write(OUT/'matched.csv',out)
(RUN/'matched_sources.json').write_text(json.dumps(matches))
print('matched check passed')
