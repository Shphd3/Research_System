"""Paired disjoint-document transfer and real QA local interventions at Qwen3 L19."""
import time, json, os
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from qwen import Model, BLOCKS, load_doc, qa_bank, query_rows, flip, portion
from split import DEFS,basis,dirder,library,sub,partition,length,add,linear,dot,parts,proposal,check_math

def dump(path,obj):
    tmp=path.with_suffix('.tmpr')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)
def asplain(d):
    return {k:t.detach().cpu().tolist() for k,t in d.items()}

def prepare(m,root,out,scale=1):
    name=m.name
    start=time.monotonic()
    tick=lambda:round(time.monotonic()-start,2)
    U,S,V=basis(m.W)
    print('SVD',name,S.shape,tick())
    assert float((m.W-(U*S)@V.T).norm()/m.W.norm())<1e-4
    nf,nt=256//scale,max(2,32//scale)
    fit,fit_docs=load_doc(root,'sae_fit',nf,strata=True)
    test,test_docs=load_doc(root,'fresh',nt,strata=True)
    assert not set(fit_docs.flatten())&set(test_docs.flatten())
    def observe(tok,want_act):
        gs,features,ce0=[],[],[]
        for t in tok:
            w=torch.zeros_like(m.W,requires_grad=True)
            ce=[]
            for i in range(0,len(t),8):
                x=m.data(t[i:i+8])
                loss,aux=m.loss(x,(w,None),grab=want_act)
                (loss.sum()/(len(t)*64)).backward()
                if want_act:features.append(aux['x']@V)
                ce.append(loss.detach())
            gs.append(dirder(w.grad,U,V))
            ce0.append(torch.cat(ce))
            print('source',name,len(t),len(gs),float(ce0[-1].mean()),tick())
        assert torch.isfinite(torch.stack(ce0)).all()
        return torch.stack(gs),torch.cat(features) if want_act else None,torch.stack(ce0)
    d,acts,c0=observe(fit,True)
    idx,scores,threshold=library(S,acts,d)
    ag=acts.reshape(3,nf,64,-1)
    contrib=(ag.square()).mean((1,2))
    af=(ag.abs()>threshold[1]).float().mean((1,2))
    del acts,ag
    frozen={k:sub(U,V,idx[k]) for k in DEFS}
    selection={k:dict(u=u.cpu(),v=v.cpu(),indices=idx[k].cpu()) for k,(u,v) in frozen.items()}
    torch.save(selection,out/f'basis_{name}.pt')
    # Scores and selected directions are frozen before evaluating transfers.
    print('selected',name,{k:idx[k].tolist()for k in DEFS},tick())
    probe,_,t0=observe(test,False)
    cached=[m.data(t)for t in test]
    result=[]
    with torch.no_grad():
        for key in DEFS:
            ids=idx[key]
            u,v=frozen[key]
            for source in range(3):
                g=d[source][ids]
                vec=.02*g/g.norm().clamp_min(1.e-15)
                update=-(u*vec)@v.T
                for target,batch in enumerate(cached):
                    ce1=torch.cat([m.loss(portion(batch,i,i+8),(update,None))[0] for i in range(0,nt,8)])
                    gain=t0[target].double()-ce1.double()
                    assert gain.isfinite().all()
                    result.append(dict(definition=key,source=source,target=target,N=gain.numel(),
                        predicted=float((probe[target,ids]*vec).sum()),actual=float(gain.mean()),
                        positive_docs=float((gain.mean(1)>0).float().mean()),delta_norm=float(update.norm()),
                        gains=gain.mean(1).tolist()))
            print('transfer',name,key,tick())
    np.savez(out/f'profiles_{name}.npz',**{k:v.cpu().numpy()for k,v in scores.items()},
             deriv=d.cpu().numpy(),heldout_deriv=probe.cpu().numpy(),source_energy=contrib.cpu().numpy(),
             source_hits=af.cpu().numpy(),threshold=threshold,fit_loss=c0.cpu().numpy(),test_loss=t0.cpu().numpy(),
             fit_docs=fit_docs,test_docs=test_docs)
    dump(out/f'transfer_{name}.json',result)
    return frozen,dict(fit=fit.size//65*64,heldout=test.size//65*64,seconds=tick(),ntp=float(t0.mean()))

def evaluate(m,panels,params,gate,diag=True):
    with torch.no_grad():
        read={}
        for key,batch in panels.items():
            ls,aux=m.loss(batch,params,gate,diag=diag)
            assert ls.isfinite().all()
            rec={'nll':ls,'gap':aux['gap'],'top1':(batch['y']==aux['argmax']).int()}
            if diag:
                for label in ('p_evidence','p_other','margin','head_margin'):rec[label]=aux[label]
            read[key]=asplain(rec)
        return read
def learn_sign(alpha,dh):
    return (alpha-.1*torch.sign(dh)).clamp(0,1)
def qa_arm(m,train,panels,u,v,mode,lr=.0016):
    params,gate=m.initial(True,expert=(mode!='dense'))
    a=torch.tensor(.5,device=m.device)
    old_diff=None
    steps,seen=[],0
    evs=[]
    for j,batch in enumerate(train):
        losses,aux=m.loss(batch,params,gate,grab=True)
        grads=torch.autograd.grad(losses.mean(),[p for p in params if p is not None])
        seen+=len(losses)
        with torch.no_grad():
            rec={'loss':losses.mean(),'alpha':a,'seen':torch.tensor(seen)}
            if mode=='dense':
                change=(grads[0],)
            else:
                gw,g=grads
                den=gw.norm().clamp_min(1e-20)
                relative=(gw-g.sum(0)).norm()/den
                if j==0: assert relative<1e-4,float(relative)
                H,X,Z=partition(g,u,v)
                g0,g1,contrast=parts(g,u,v)
                if old_diff is not None:
                    dh=dot(grads,old_diff)
                    rec['hyper_grad']=dh
                    a=learn_sign(a,dh)
                if mode=='learn':old_diff=linear(add(g1,g0,-1),-lr)
                rec['alpha_used']=a
                change=proposal(g,u,v,mode,a)
                p=aux['p'][batch['valid']]
                qg=aux['p'][torch.arange(len(losses),device=a.device),batch['q']]
                rec.update(relative=relative,xenergy=X.square().sum()/g.square().sum().clamp_min(1.e-20),
                  Henergy=H.square().sum()/g.square().sum().clamp_min(1.e-20),
                  xnorm=X.norm(),norm0=length(g0)*lr,norm1=length(g1)*lr,
                  X_coherent=X.sum(0).norm()/X.norm().clamp_min(1e-20),xcontrast=contrast.norm(),
                  load=p.mean(0),qload=qg.mean(0),q_self=qg.square().sum(1).mean(),
                  q_cross=(qg@qg.T)[~torch.eye(len(losses),dtype=torch.bool,device=a.device)].mean())
                # Frobenius norm of the actual linear map at each answer query, accounting for its gate.
                z=torch.stack([change[0].flatten(),*change[1].flatten(1)])
                gram=z@z.T
                coeff=torch.cat([torch.ones(len(qg),1,device=a.device),qg],1)
                rec['query_norm']=(((coeff@gram)*coeff).sum(1).clamp_min(0).sqrt().mean())*lr
                applied=F.linear(aux['x'],change[0])
                from split import delta
                applied+=delta(aux['x'],change[1],aux['p'])
                rec['write_rms']=applied[batch['valid']].square().mean().sqrt()*lr
            rec['norm']=length(change)*lr
            for t,grad in zip(params,change):
                t.add_(grad,alpha=-lr)
            rec['parameter_norm']=length([p for p in params if p is not None])
            steps.append(asplain(rec))
        if j in (0,len(train)-1):evs.append(evaluate(m,panels,params,gate))
    assert seen==40
    return dict(steps=steps,after=evs[0],finish=evs[-1])

def qa_test(m,root,out,dirs,replicates=4):
    rows=qa_bank(root)
    start=time.monotonic()
    for r in range(replicates):
        use=lambda s,j,o:query_rows(rows,s,j,o)
        sets=dict(write=use('tail_fit',r,0),reverse=use('tail_fit',r,1),new=use('tail_eval',r,1),high=use('common_eval',r,1))
        sets['swap']=list(map(flip,sets['reverse']))
        assert all(a['fact']==b['fact'] for a,b in zip(sets['write'],sets['reverse']))
        updates=[use('common_fit',r*4+i,0) for i in range(4)]
        train=[m.qa(sets['write'])]+[m.qa(b) for b in updates]
        panels={k:m.qa(b) for k,b in sets.items()}
        base=evaluate(m,panels,None,None)
        baseout=dict(base=base,update_facts=[[r['fact']for r in part]for part in updates],
            facts={k:[dict(fact=t['fact'],order=t['order'],label=t['target_id'],group=t['group'],query=t['query'],
             evidence=t['evidence'],distractor=t['distractor'],equal_span=len(t['evidence'])==len(t['distractor']),
             repeated=any(t[key]['sentence'].count(t[key]['answer'])!=1 for key in ('target','competitor')),
             popularity=t['target']['popularity']) for t in s]for k,s in sets.items()})
        dump(out/f'qa_{m.name}_{r}_base.json',baseout)
        for k in ['Dense',*DEFS]:
            u,v=dirs.get(k,dirs['S'])
            runs={}
            for mode in (['dense']if k=='Dense'else ['a0','a1','equal','shrink','mid','learn']):
                res=qa_arm(m,train,panels,u,v,mode)
                for key in sets:
                    if m.name in ('v','o'):
                        assert base[key]['margin']==res['after'][key]['margin']==res['finish'][key]['margin']
                runs[mode]=res
            dump(out/f'qa_{m.name}_{r}_{k}.json',runs)
            print('qa',m.name,r,k,round(time.monotonic()-start,2))
    return dict(replicates=replicates,qa_seconds=time.monotonic()-start)

def load_bases(path,device='cuda'):
    z=torch.load(path,map_location=device,weights_only=True)
    return {k:(v['u'],v['v'])for k,v in z.items()}
def work(root,out,rank,stage):
    if stage.startswith('ntp'):
        from ntp import ntp_test
        return ntp_test(root,out,rank,stage)
    name=BLOCKS[rank]
    m=Model(name)
    tok,_=load_doc(root,'sae_dev',2)
    info=dict(name=name,verify=m.verify(tok),math=check_math())
    print('smoke',info)
    if stage.startswith('rep'):
        dirs,record=prepare(m,root,out)
        info.update(record)
    else:
        dirs=load_bases(root/'rep-r1'/f'basis_{name}.pt')
    if stage in ('rep','qa'):
        info.update(qa_test(m,root,out,dirs))
    return info
