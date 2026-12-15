"""N6. Equal token, equal absolute position, different preceding text. Frozen single-site V and O interventions."""
import numpy as np,torch
from torch.nn import functional as F
from fold import table,original
from telemetry import write_json
from qwen import portion
def match(ids,rank,word=279):
    rng=np.random.default_rng(121521+rank)
    seen=set();pairs=[]
    for t in rng.permutation(np.arange(2,56)):
        keep=[int(i)for i in rng.permutation(np.where(ids[:,t]==word)[0])if i not in seen]
        for l,r in zip(keep[::2],keep[1::2]):
            seen.update([l,r])
            pairs.append((l,r,int(t)))
    assert len(seen)==2*len(pairs)
    return pairs
@torch.no_grad()
def compare(m,b,par,calx,train,valid,docs,val,ref,rank,out):
    word=279
    pairs=match(valid,rank,word)
    if not pairs:
        write_json(out/(b+'_swap.json'),dict(count=0));return
    ind=torch.tensor([i for left,right,_ in pairs for i in (left,right)],device=m.device)
    loc=torch.tensor([t for _,_,t in pairs for j in range(2)],device=m.device)
    ix=torch.arange(len(ind),device=m.device)
    assert (torch.as_tensor(valid,device=m.device)[ind,loc]==word).all()
    W,D,route=par[:3]
    h=val['h'].index_select(0,ind)
    sub=dict(h=h,y=val['y'].index_select(0,ind))
    src=getattr(m.att,b+'_proj')
    samples=[]
    hk=src.register_forward_hook(lambda l,args,out:samples.append(args[0].detach()))
    try:
        for j in range(0,len(ind),8):
            rows=h[j:j+8]
            pos,rot=m.rot(rows)
            m.run_layers(rows,[m.layers[m.i]],pos,rot)
    finally:hk.remove()
    X=torch.cat(samples)
    p=table(X,route)
    calib=table(calx,route)
    mask=torch.as_tensor(train[:,:-1]==word,device=m.device)
    assert int(mask.sum())>0
    w0=p[ix,loc]
    partner=ix^1
    edits={'base':w0,'swap':w0[partner],'word':calib[mask].mean(0),'global':calib.mean((0,1)),'skip':torch.zeros_like(w0)}
    loss={}
    # The hook replaces one matrix output and preserves the true downstream computation.
    for key,gates in edits.items():
        pi=p.clone()
        pi[ix,loc]=gates
        content=F.linear(X,W)+original(X,pi,D)
        ce=[]
        for j in range(0,len(h),8):
            handle=src.register_forward_hook(lambda mod,x,y:content[j:j+8])
            try:ce.append(m.loss(portion(sub,j,j+8))[0].double())
            finally:handle.remove()
        loss[key]=torch.cat(ce,0)
    err=float((loss['base']-ref[ind]).abs().max())
    eye=torch.arange(64,device=m.device)[None,:]<loc[:,None]
    pre=max(float((v-loss['base']).abs()[eye].max()) for v in loss.values())
    assert pre<.002 and err<.002,(pre,err)
    outrow=[]
    for k,(l,r,t)in enumerate(pairs):
        for j,u in enumerate((l,r)):
            a=2*k+j
            rec=dict(pair=k,document=int(docs[u]),partner=int(docs[r if j==0 else l]),position=t,word=word,
                same_top=int(w0[a].argmax()==w0[a^1].argmax()),gate_l1=float((w0[a]-w0[a^1]).abs().sum()),
                same_label=int(valid[l,t+1]==valid[r,t+1]),base=float(loss['base'][a,t]))
            for key,vv in loss.items():
                if key=='base':continue
                dif=vv[a]-loss['base'][a]
                rec[key+'_next']=float(dif[t])
                rec[key+'_later']=float(dif[t+1:t+9].mean())
                rec[key+'_total']=float(dif[t:].sum())
            outrow.append(rec)
    write_json(out/(b+'_swap.json'),dict(count=len(pairs),rows=outrow,baseline_max=err,prefix_max=pre,train_count=int(mask.sum())))
