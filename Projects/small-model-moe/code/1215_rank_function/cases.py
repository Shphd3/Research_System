"""Interventions on held-out evaluations, strictly frozen before/after each ablation."""
import os,sys,json,csv,time,hashlib
from pathlib import Path
import torch,numpy as np
import torch.nn.functional as F
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent/k)for k in ('1215_attention_update_allocation','1204_attention_cluster_hypothesis')]
ROOT=Path('/data/250010109/MoE_Router/experiments/1215_attention_update_allocation')
RUN=ROOT.parent/'1215_rank_function'
OUT=D.parents[3]/'daily_research_reports/1215/rank_results'
def write(path,rows):
    with path.open('w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def hook(mat,kind,sd):
    gen=torch.Generator().manual_seed(sd)
    perm=torch.randperm(len(mat),generator=gen).to(mat.device)
    sign=(torch.randint(0,2,(len(mat),),generator=gen)*2-1).to(mat)
    def f(m,x,h):
        z=F.linear(x[0],mat)
        if kind=='rand':z=z[...,perm]*sign
        if kind=='scale':z=h*(z.norm(dim=-1,keepdim=True)/h.norm(dim=-1,keepdim=True).clamp_min(1e-12))
        return h-z
    return f
def town():
    from world import World,ANSWER,TOWNS,JOBS,TOOLS,IDX,VOCAB
    from tiny import LM,objective
    from split import library,basis,dirder,DEFS
    torch.set_num_threads(3)
    results=[];info={};trace_cases=[];conds=[]
    for seed in range(12151,12155):
        w=World(seed,'cpu')
        base=ROOT/'syn-r2'/('seed'+str(seed));p=base/'o_dense_S_plain_0.001'
        mf=json.loads((base/'pre/manifest.json').read_text())
        assert all(w.manifest()[k]==mf[k] for k in ['stream','bank','discovery','exposures'])
        final=torch.load(p/'final.pt',weights_only=False,map_location='cpu')
        assert final['seed']==seed and final['step']==768
        m=LM();m.load_state_dict(final['model']);m.eval()
        log=json.loads((p/'result.json').read_text());last=log['hist'][-1]
        @torch.no_grad()
        def assess():
            pred=m(w.bank[:,:ANSWER+1])[:,ANSWER]
            prob=-torch.log_softmax(pred,dim=-1)
            loss=prob[torch.arange(len(pred)),w.bank[:,ANSWER+1]].reshape(192,4)
            assert torch.isfinite(loss).all()
            y=pred.argmax(1)
            return loss,(y==w.bank[:,ANSWER+1]).reshape(192,4).float(),y.reshape(192,4)
        l0,a0,y0=assess()
        assert abs(a0[w.rare,:3].mean().item()-last['macro_acc'])<1e-5 and abs(l0[w.rare,:3].mean().item()-last['tail'])<.0001
        info[seed]=dict(sha=sha(p/'final.pt'),acc640=log['hist'][-3]['macro_acc'],acc768=last['macro_acc'],blocks={})
        def collect(b,name,ctrl,vi,sd,l,a,y):
            for idx,title in [(w.reg,'ordinary'),(w.rare,'exception')]:
                for start,stop,variant in [(0,3,'seen'),(3,4,'novel')]:
                    i=idx,slice(start,stop)
                    good=a0[i].bool()
                    results.append(dict(seed=seed,block=b.upper(),name=name,ctrl=ctrl,draw=sd,group=title,template=variant,n=len(idx),start_loss=float(l0[i].mean()),start_acc=float(a0[i].mean()),loss=float(l[i].mean()),delta=float((l[i]-l0[i]).mean()),acc=float(a[i].mean()),ncorrect=int(good.sum()),correct_delta=float((l[i]-l0[i])[good].mean())if good.any() else '',lost=int((a[i]<a0[i]).sum()),gained=int((a[i]>a0[i]).sum())))
            if ctrl=='delete' and seed==12152:
                for x in [j for j in range(192)if j%16==0]:
                    trace_cases.append(dict(town=TOWNS[x//16],job=JOBS[x%16],exposure=w.exposures[x],truth=TOOLS[w.answers[x]],block=b.upper(),name=name,before=VOCAB[y0[x,0]],after=VOCAB[y[x,0]],start_nll=float(l0[x,0]),nll=float(l[x,0])))
        for b in 'qkvo':
            layer=getattr(m.layers[1],b);W=layer.weight
            u,s,v=basis(W)
            assert ((u*s)@v.T-W.detach()).abs().max()<1e-5
            acts=[];der=[]
            for idx in w.disc:
                ids=w.bank[idx];trace={}
                loss=objective(m(ids[:,:-1],trace=trace),ids)
                acts.append(trace[b].detach()@v)
                der.append(dirder(torch.autograd.grad(loss,W)[0],u,v))
            sel,_,_=library(s,torch.cat(acts),torch.stack(der),seed=w.seed+31)
            info[seed]['blocks'][b]={k:sel[k].tolist() for k in DEFS}
            todo=[(k,sel[k])for k in DEFS]+[(str(k),torch.arange(k,96)) for k in [12,24,48,72,84,96]]
            for name,vi in todo:
                delta=(u[:,vi]*s[vi])@v[:,vi].T
                for c,sd in [('delete',0)]+([('rand',t)for t in range(8)]+[('scale',0)] if name in list('FEST')else []):
                    handle=layer.register_forward_hook(hook(delta,c,sd+770))
                    try:out=assess()
                    finally:handle.remove()
                    collect(b,name,c,vi,sd,*out)
            assert torch.equal(assess()[0],l0)
        print(seed,info[seed]['acc640'],info[seed]['acc768'])
    write(OUT/'town.csv',results);write(OUT/'carpenter.csv',trace_cases)
    (RUN/'town.json').write_text(json.dumps(info))
if __name__=='__main__':town()
