"""Frequent-only low-start Qwen curriculum, balanced by independent base-LM retention."""
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from qwen_common import *

GRID=(0,5,10,15,20,25,30,35,40,45,50,55,60,70,80,90,100,110,120,135,150,175,200,225,250,300,350,400,475,550,650,800,1000)
WIKI_CE=.20
WIKI_KL=6.
WIKI_BATCH=12


@torch.inference_mode()
def entity_score(model,p,idx,classes,bridge=False):
    out={}
    for off in range(0,len(idx),32):
        row=take(p,idx[off:off+32]);x,pos=arrays(row,bridge)
        h=model.forward_features(x,pos)[0]
        rec=dense_outputs(h[:,0],model,row,classes)
        if bridge:
            options=tensor(row['u_choices']);v=logits(model,h[:,1]);j=v.gather(1,options).argmax(-1)
            rec['u_pred']=cpu(options.gather(1,j[:,None])[:,0])
        merge(out,rec)
    return concat(out)


@torch.inference_mode()
def wiki_score(model,zd,dd,original=False):
    wi=wiki_dev_indices(dd,4);pp=wiki_dev_columns();out=[]
    for off in range(0,len(wi),4):
        ids=tensor(np.asarray(zd[wi[off:off+4]]).copy());pos=tensor(np.broadcast_to(pp,(len(ids),len(pp))).copy())
        h=native(model,ids,pos) if original else model.forward_features(ids,pos)[0]
        out.append(score_nll(model,h,ids,pos))
    return np.concatenate(out)


def split_score(model,split,classes):
    orig=panel(split);edit=panel(split,'key_edit');ix=rare_indices(orig)
    a=entity_score(model,orig,ix,classes);b=entity_score(model,edit,ix,classes)
    correct=(a['pred4']==orig['answer_ids'][ix])&(b['pred4']==edit['answer_ids'][ix])
    return float(correct.mean()),dict(row=orig['row_id'][ix],family=orig['family_id'][ix],orig_gold=orig['answer_ids'][ix],
                                     key_gold=edit['answer_ids'][ix],**{'orig_'+k:v for k,v in a.items()},**{'key_'+k:v for k,v in b.items()})


def course(seed,batch=32):
    folder=OUT/f'course_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').is_file():return
    train=panel('train');classes=candidates(train);hi=np.flatnonzero(np.isin(train['frequency'],[16,8]))
    zd,dd=langs('dev');zt,_=langs('train')
    m=LookupModel(seed,rank=16);params=list(m.updates.parameters());opt=torch.optim.AdamW(params,lr=.00045,weight_decay=0.)
    order=ordered(seed,hi,GRID[-1]*batch);worder=ordered(seed+4092,np.arange(len(zt)),GRID[-1]*WIKI_BATCH)
    wpos=np.random.default_rng(seed+9202).integers(63,255,size=len(worder));original=wiki_score(m,zd,dd,True)
    cfg=prepare_qkv_config(seed,'course');cfg.update(rank=16,layers=list(range(12,18)),batch=batch,wiki_batch=WIKI_BATCH,steps=GRID,
        order_sha=sha_array(order),wiki_order_sha=sha_array(worder),wiki_columns_sha=sha_array(wpos),wiki_kl=WIKI_KL,wiki_ce=WIKI_CE,
        rule='prefer earliest calibration .27-.39, then closest .325 in .20-.45; development base-relative Wikipedia budget <=.05; independent validation once per fresh reserve')
    dump(folder/'config.json',cfg);writer=SummaryWriter(str(folder/'tensorboard'))
    start=0;ei=wi=et=wt=0;history=[];time0=time.monotonic();checkpoint=folder/'resume.pt'
    if checkpoint.exists():
        st=torch.load(checkpoint,map_location='cuda',weights_only=False);m.updates.load_state_dict(st['state']);opt.load_state_dict(st['opt'])
        start,ei,wi,et,wt=st['step'],st['ei'],st['wi'],st['et'],st['wt'];history=st['history']
    verified=False;selected=None
    def snap(step):
        ratio,raw=split_score(m,'calibration',classes);wv=wiki_score(m,zd,dd)
        st=dict(step=step,rare_both=ratio,wiki_delta=float(np.mean(wv-original)),entity_input_tokens=ei,replay_input_tokens=wi,
                entity_targets=et,replay_targets=wt,rare_training_exposures=0)
        history.append(st);dump(folder/'calibration.json',history)
        m.save_adapter(folder/f'course_step_{step}.pt',st)
        compressed(folder/f'cal_step_{step}.npz',**raw,wiki_dev_nll=wv,wiki_native=original)
        torchsave(checkpoint,dict(step=step,ei=ei,wi=wi,et=et,wt=wt,state=m.updates.state_dict(),opt=opt.state_dict(),history=history))
        writer.add_scalar('validation/calibration_rare_pairs',ratio,et+wt);writer.add_scalar('validation/wiki_delta',st['wiki_delta'],et+wt);writer.flush()
        print('course',seed,step,st,flush=True);return st
    def target(r):return .20<=r['rare_both']<=.45 and r['wiki_delta']<=.05
    if not history:snap(0)
    def choose_now():
        ok=[r for r in history if target(r)]
        if not ok:return None
        current=history[-1]
        best=min(ok,key=lambda r:(abs(r['rare_both']-.325),r['step']))
        if .27<=best['rare_both']<=.39 or current['rare_both']>.45 or current['step']==GRID[-1]:
            return best
    selected=choose_now()
    try:
        for step in range(start+1,GRID[-1]+1):
            if selected:break
            repair=step>250 and max(h['rare_both'] for h in history if h['step']<=250)<.20
            row=take(train,order[(step-1)*batch:step*batch]);ids,pos=arrays(row,True,repair)
            z=m.forward_features(ids,pos)[0];targets=[tensor(row['answer_ids']),tensor(row['u_ids'])]
            if repair:targets.append(targets[0])
            tg=torch.stack(targets,1)
            sl=F.cross_entropy(logits(m,z).flatten(0,1),tg.ravel())
            wr=worder[(step-1)*WIKI_BATCH:step*WIKI_BATCH];wp=wpos[(step-1)*WIKI_BATCH:step*WIKI_BATCH]
            wids,p,yy,n=sparse_wiki_stream(zt,wr,wp)
            teacher=logits(m,native(m,wids,p)[:,0]);me=logits(m,m.forward_features(wids,p)[0][:,0])
            ce,kl=teacher_loss(me,teacher,yy);loss=sl+WIKI_CE*ce+WIKI_KL*kl
            opt.zero_grad(set_to_none=True);loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));opt.step()
            nentity=tg.numel()
            et+=nentity;wt+=len(wr);ei+=int((pos[:,-1]+1).sum());wi+=n
            log=dict(step=step,known_bridge_aux=repair,lm=float((nentity*sl+len(wr)*ce)/(nentity+len(wr))),task_ce=float(sl),wiki_ce=float(ce),
                     kl=float(kl),loss=float(loss),grad=grad,entity_input_tokens=ei,replay_input_tokens=wi,entity_targets=et,replay_targets=wt,
                     rare_exposures=0,lr=.00045)
            jsonl(folder/'train.jsonl',log)
            for key,value in [('train_lm_loss',log['lm']),('train_total_loss',log['loss']),('loss_component/replay_kl_weighted',WIKI_KL*log['kl'])]:
                writer.add_scalar('tokens/'+key,value,et+wt);writer.add_scalar('updates/'+key,value,step)
            writer.add_scalar('updates/grad_norm',grad,step);writer.add_scalar('progress/tokens_seen',et+wt,step)
            if step in GRID:snap(step);selected=choose_now()
        attempts=[]
        ok=sorted([r for r in history if target(r)],key=lambda r:(abs(r['rare_both']-.325),r['step']))
        if selected is not None:ok=[selected]+[r for r in ok if r!=selected]
        for j,r in enumerate(ok[:3]):
            split='validation' if j==0 else 'course_reserve'+str(j)
            try: panel(split)
            except (FileNotFoundError, ValueError,KeyError):break
            cp=folder/f"course_step_{r['step']}.pt"
            m.updates.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['state'])
            acc,d=split_score(m,split,classes);compressed(folder/f'{split}_chosen.npz',**d)
            attempts.append(dict(split=split,cal_step=r['step'],calibration=r['rare_both'],confirmed=acc))
            if .20<=acc<=.45:
                selected=r;verified=True;break
        if not verified and not selected:selected=min(history,key=lambda r:abs(r['rare_both']-.325)+max(r['wiki_delta']-.05,0)*10)
        cp=folder/f"course_step_{selected['step']}.pt"
        m.updates.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['state'])
        m.save_adapter(folder/'adapter.pt',dict(actual_step=selected['step'],gate_pass=verified,config=digest(folder/'config.json')))
        dump(folder/'result.json',dict(seed=seed,gate=verified,selected=selected,verification=attempts,
            saved_sha256=digest(folder/'adapter.pt'),teacher_source='original frozen Qwen3-0.6B FP32 vocabulary scores',elapsed=time.monotonic()-time0))
    finally:writer.close()
