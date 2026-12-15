"""S9: reopening exactly the same training buffer. Match start, original optimizer and sequence."""
from pathlib import Path
import os,time,sys,json,copy,multiprocessing as mp
import numpy as np,pandas as pd
import torch
from fold_syn import ROOT,read,make,load,cases
from synthetic import evaluate,objective,adam
from world import *
from tiny import LM
from calibrate import Scaled
from telemetry import Events,check_events,save_state,write_json
OUT=ROOT/os.environ.get('REPLAY_ID','resume-c1')
def restore(p,arm,b):
    state=torch.load(p/'final.pt',map_location='cpu',weights_only=True)
    assert state['step']==768 and state['tokens']==688128
    if arm=='dense':
        m=LM();m.load_state_dict(state['model'])
        q=m.layers[1].o.weight
        main=[t for t in m.parameters()if t is not q]
    else:
        m=load(p,b)
        m.adapter.router.requires_grad_(not arm.endswith('Fixed'))
        main=[t for k,t in m.named_parameters() if not k.startswith('adapter.')]+[m.adapter.router]
        q=m.adapter.D
    m.train()
    opt=adam([dict(params=main,lr=.1),dict(params=[q],lr=.1)],.1,'cpu')
    conf=state['opt']
    for g in conf['param_groups']:g.update(fused=False,foreach=False)
    opt.load_state_dict(conf)
    for t in main+[q]:
        assert opt.state[t]['exp_avg'].shape==t.shape and int(opt.state[t]['step'])==768
    assert len(main)+1==len(list(m.parameters()))
    return m,opt
def pairs(tag):
    for part in cases(tag):
        yield part
        _,seed,s,path,_,_,arm=part
        if arm=='read':
            for k,r in read(path/'order.json'):
                if k!='dense':continue
                q=k+('_%g_%g'%tuple(r) if tag=='s3'else '_x'+str(r))
                if tag=='s3'and not read(path/q/'qual.json')['primary']:continue
                yield tag,seed,s,path,q,'o','dense'
def capture(m,w,init,method,meta,restore,writer,details):
    # Predictions for all four phrasings. Check all three training phrasings against evaluate().
    with torch.no_grad():
        ids=w.bank
        z=m(ids[:,:-1])[:,ANSWER]
        nll=-z.log_softmax(-1)[torch.arange(len(z)),ids[:,ANSWER+1]]
        correct=(z.argmax(-1)==ids[:,ANSWER+1])
        nll=nll.view(192,4)[w.rare_t];correct=correct.view(192,4)[w.rare_t].float()
        score=evaluate(m,w)
    assert abs(float(nll[:,:3].mean())-score['tail'])<.0001
    if method=='origin':assert abs(score['tail']-init[-1]['tail'])<.001
    writer.append({**meta,'method':method,**{k:score[k]for k in ('tail','old','general','unseen','unseen_acc','macro_acc')}})
    for j,cell in enumerate(w.rare):
        a0=init[-3]['cell_acc'][j]
        a1=init[-1]['cell_acc'][j]
        if method=='origin':assert abs(a1-float(correct[j,:3].mean()))<.001
        details.append(dict(**meta,method=method,index=j,cell=int(cell),count=int(w.exposures[cell]),recent=int(restore[cell]),
                    after_mix=a0,after_replay=a1,acc=float(correct[j,:3].mean()),nll=float(nll[j,:3].mean()),
                    unseen=float(nll[j,3]),hit=float(correct[j,3])))
def step(opt,m,ids):
    opt.zero_grad(set_to_none=True)
    loss=objective(m(ids[:,:-1]),ids)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    return loss.detach()
def one(config):
    tag,seed,style,path,name,b,arm,qual=config
    q=path/name
    d=OUT/tag/f'seed{seed}'/arm
    if qual:d=OUT/tag/'smoke'/arm
    d.mkdir(parents=True)
    w=make(seed,'normal')
    state=read(q/'result.json')['hist']
    assert state[-3]['step']==640
    m,opt=restore(q,arm,b)
    stream=w.stream[WARM:WARM+8]
    seen=torch.bincount(stream.flatten()//4,minlength=192)
    if qual:
        y=step(opt,m,w.bank[stream[0]])
        c,r=restore(q,arm,b)
        z=step(r,c,w.bank[stream[0]])
        assert torch.equal(y,z) and all(torch.equal(u,v)for u,v in zip(m.parameters(),c.parameters()))
        write_json(d/'proof.json',dict(token_increment=896,start=688128,from_step=768,loss=float(y),step=int(opt.state[opt.param_groups[0]['params'][0]]['step'])))
        return 0
    writer=[];details=[]
    meta=dict(family=tag,seed=seed,arm=arm,base_lr=opt.param_groups[0]['lr'],extra_lr=opt.param_groups[1]['lr'],
              exposure=int(seen[w.rare_t].sum()),available=int((seen[w.rare_t]==0).sum()))
    def score(model,label):capture(model,w,state,label,meta,seen,writer,details)
    score(m,'origin')
    if arm!='dense':
        gain=pd.read_csv(ROOT/'reviews'/f'gain_{tag}_raw.csv')
        for k in [1,2]:
            for phase in ['history','fixed']:
                if phase=='fixed'and k==2:continue
                data=gain[(gain.seed==seed)&(gain.arm==arm)&(gain['k']==k)&(gain.tune==phase)]
                assert len(data)==1
                h=data.iloc[0]
                clone=copy.deepcopy(m)
                block=getattr(clone.layers[1],b)
                fn=Scaled(block.weight,m.adapter.D,m.adapter.router,k,h.factor)
                clone.adapter=None
                setattr(clone.layers[1],b,fn)
                score(clone,'cal'+str(k)if phase=='history'else 'top1')
                assert abs(writer[-1]['tail']-h['tail'])<.0001
    ev=Events(d)
    ce=[];seconds=0.
    for j in range(64):
        tic=time.monotonic()
        y=step(opt,m,w.bank[stream[j%8]])
        seconds+=time.monotonic()-tic
        ce.append(float(y))
        ev.log(769+j,688128+(j+1)*896,896,ce[-1],meta['base_lr'],{'edited_branch_lr':meta['extra_lr']})
        if j+1 in (8,16,64):score(m,'replay'+str(j+1))
    ev.close()
    proof=check_events(d,832,745472)
    info=dict(seed=seed,form=arm,steps=64,tokens=64*896,steps_before=768,tokens_before=688128,source=str(q),
              seconds=seconds,events=proof,trace=ce,scores=writer)
    write_json(d/'result.json',info)
    save_state(d/'final.pt',dict(model=m.state_dict(),opt=opt.state_dict(),seed=seed,step=832,tokens=745472,arm=arm))
    pd.DataFrame(details).to_csv(d/'items.csv',index=False)
    return 1
if __name__=='__main__':
    torch.set_num_threads(1)
    tag=sys.argv[1]
    plans=list(pairs(tag))
    assert len(plans)==48
    d=OUT/tag
    d.mkdir(parents=True)
    for p in plans[:3]:one((*p,True))
    assert len(list((d/'smoke').glob('*/proof.json')))==3
    print('qualification passed',flush=True)
    with mp.get_context('fork').Pool(6)as pool:
        count=0
        for status in pool.imap_unordered(one,[(*a,False)for a in plans]):
            count+=status
            if count%8==0:print('count',count,flush=True)
    assert count==48
    (d/'DONE').write_text('48\n')
