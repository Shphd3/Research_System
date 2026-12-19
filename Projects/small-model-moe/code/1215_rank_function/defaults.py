"""Post hoc diagnosis: which other answer gained versus truth? Same held-out town."""
from cases import *
from world import World,ANSWER,TOOLS,IDX,TOWNS,JOBS,VOCAB
from tiny import LM
torch.set_num_threads(3)
rows=[]
for seed in range(12151,12155):
    w=World(seed,'cpu')
    path=ROOT/'syn-r2'/('seed'+str(seed))/'o_dense_S_plain_0.001/final.pt'
    m=LM()
    m.load_state_dict(torch.load(path,weights_only=False,map_location='cpu')['model'])
    m.eval().double()
    ids=w.bank[:,:ANSWER+1];answers=w.bank[:,ANSWER+1]
    base=m(ids)[:,ANSWER]
    raw=F.cross_entropy(base,answers,reduction='none').reshape(192,4)[:,:3].mean(1)
    layers=[getattr(m.layers[1],b)for b in 'qkvo']
    ws=[l.weight for l in layers]
    # Per-town per-job loss, 150 gradient rows on regular tasks. Never take a step on an exception.
    grads={}
    for t in range(12):
        ix=w.reg[w.reg//16!=t]
        grads[t]=torch.autograd.grad(raw[ix].sum(),ws,retain_graph=True)
    for z in w.rare:
        t=z//16;job=z%16
        matched=w.reg[w.reg%16==job]
        if str(job) not in grads:
            grads[str(job)]=torch.autograd.grad(raw[matched].sum(),ws,retain_graph=True)
        assert (matched//16!=t).all()
        xi=slice(z*4,z*4+3);label=answers[xi];pref=IDX[TOOLS[job]]
        rest=[IDX[x]for x in TOOLS if IDX[x]!=pref and IDX[x]!=label[0]]
        assert len(rest)==14
        with torch.no_grad():
            h=base[xi].detach();original=h.argmax(1)
            for b,l,g,k in zip('QKVO',layers,grads[t],grads[str(job)]):
                for src,vec in [('all',g),('same_job',k),('others',g-k)]:
                    step=vec*(.001/vec.norm())
                    hand=l.register_forward_hook(hook(step,'delete',0))
                    try:out=m(ids[xi])[:,ANSWER]
                    finally:hand.remove()
                    diff=out-h
                    truth=diff[torch.arange(3),label]
                    d=F.cross_entropy(out,label,reduction='none')-F.cross_entropy(h,label,reduction='none')
                    for i in range(3):
                        rows.append(dict(seed=seed,town=TOWNS[t],job=JOBS[job],exposure=w.exposures[z],template=i,block=b,source=src,correct=int(original[i]==label[i]),item=VOCAB[label[i]],default=TOOLS[job],before=VOCAB[original[i]],delta=float(d[i]),default_vs_truth=float(diff[i,pref]-truth[i]),others_vs_truth=float(diff[i,rest].mean()-truth[i]),default_vs_others=float(diff[i,pref]-diff[i,rest].mean())))
    print(seed)
write(OUT/'defaults.csv',rows)
with open(OUT/'transfer_summary.csv',encoding='utf-8-sig')as f:
    for x in csv.DictReader(f):
        if x['mode']!='full' or float(x['norm'])!=.001:continue
        vals=[r for r in rows if str(r['seed'])==x['seed'] and r['source']=='all' and r['block']==x['block']]
        assert abs(np.mean([r['delta']for r in vals])-float(x['exception']))<1e-10
print('cross-check passed')
