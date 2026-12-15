"""Second-hop retrieval curriculum with paired fact swaps and training-only gold span supervision."""
import json
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
from qwen_common import *
from qwen_course import split_score,wiki_score
from qwen_fit import batch_inputs
from split_model import H,KV,HEAD

MARKS=(0,10,20,30,40,50,60,75,90,110,130,150,175,200,225,250,275,300,340,380,425,475,525,600,700,800,950,1100,1300)
SCAN_LAYERS=(13,15,17)
B=16;W=12


def snippets(docs,selection,step,classes):
    rows=[];stop=[];truth=[];evidence=[]
    for k,i in enumerate(selection):
        d=docs[i];entity=d['u'];tag=('%' if d['family_id']%2 else '&')
        lines=d['text'].splitlines();all_second=[t for t in lines if t.startswith('& ') or t.startswith('% ')]
        target=[t for t in all_second if t.startswith(tag+' ') and entity in t.split(' = ')[0].split()][0]
        # The training-only subproblem initially has one factual row (two distinct values),
        # then two or four rows. Its gold value still has to be retrieved from the table.
        if step<=80:
            ctx=[target] if k%2==0 else [x for x in all_second if x.startswith(tag+' ')]
            query=f'Which code corresponds to {entity}?'
        elif step<=220 and k%2==0:
            ctx=[x for x in all_second if x.startswith(tag+' ')]
            query=f'{tag} {entity} ='
        else:
            ctx=all_second
            query=(f"{tag} {entity} =" if k%2==0 else f"{d['cue_parts'][1]} {entity} ?")
        prefix='\n'.join(ctx)+'\n'+query+'\nAnswer:'
        token=TOK.encode(prefix,add_special_tokens=False).ids
        value=classes['words'][d['answer']]
        chars=sum(len(s)+1 for s in ctx[:ctx.index(target)])+target.index(' '+d['answer'],target.index('='))
        enc=TOK.encode(prefix,add_special_tokens=False)
        options=[j for j,((a,b),v) in enumerate(zip(enc.offsets,enc.ids)) if a<=chars+1<b and v==value]
        if len(options)!=1:raise ValueError((d['id'],prefix,chars,enc.offsets,value))
        evidence.append(options[0]);truth.append(value);rows.append(token);stop.append(len(token)-1)
    x=np.zeros((len(rows),max(map(len,rows))),np.int64)
    for j,row in enumerate(rows):x[j,:len(row)]=row
    return tensor(x),tensor(np.array(stop)[:,None]),tensor(truth),tensor(np.array(evidence)[:,None]),sum(map(len,rows))


def pointer(traces,query,source):
    # Supervise the mass that one or more heads allocate to the correct fact in this example.
    terms=[]
    for l in SCAN_LAYERS:
        q=traces[l]['q'];k=traces[l]['k'].repeat_interleave(H//KV,1)
        gather=query[:,None,:,None].expand(-1,H,-1,HEAD)
        chosen=q.gather(2,gather)
        scores=(chosen@k.transpose(-1,-2)).float()/HEAD**.5
        at=torch.arange(k.shape[2],device=k.device)[None,None,None,:]
        scores=scores.masked_fill(at>query[:,None,:,None],-torch.inf)
        lp=scores.log_softmax(-1).gather(-1,source[:,None,:,None].expand(-1,H,-1,1))[...,0]
        terms.append(-torch.logsumexp(lp,dim=1).mean()+np.log(H))
    return torch.stack(terms).mean()


def source_doc_list():
    with (DATA/'train.jsonl').open() as fp:return [json.loads(l) for l in fp]


def repair(seed):
    folder=OUT/f'course_repair_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    origin=OUT/f'course_{seed}'/'course_step_250.pt'
    course_source=jread(origin.parent/'calibration.json')
    initial=next(x for x in course_source if x['step']==250)
    tr=panel('train');flip=panel('train','key_edit');docs=source_doc_list();classes=candidates(tr)
    code={'words':{w:int(c) for w,c in zip(tuple(z+z for z in 'ABCDEFGHIJKLMNOP'),classes)}}
    high=np.flatnonzero(np.isin(tr['frequency'],[16,8]));order=ordered(seed+65110,high,MARKS[-1]*B)
    ws,_=langs('train');wd,domain=langs('dev');wi=ordered(seed+81812,np.arange(len(ws)),MARKS[-1]*W)
    wp=np.random.default_rng(seed+56812).integers(63,255,len(wi));fit=LookupModel.from_checkpoint(origin)
    fit.updates.requires_grad_(True);params=list(fit.updates.parameters());op=torch.optim.AdamW(params,lr=.0008,weight_decay=0.)
    base_w=wiki_score(fit,wd,domain,True)
    cfg=prepare_qkv_config(seed,'unified_second_hop_course');cfg.update(origin=str(origin),origin_sha=digest(origin),
       data_key_sha=digest(DATA/'train_key_edit.npz'),order_sha=sha_array(order),pointer=list(SCAN_LAYERS),
       primary='16 frequent dossiers each as original and exact changed second-hop fact, final y and independent first-hop u, paired margin; no gold u in ordinary answer prefix',
       subproblem='16 per step; one/two/four original table rows gradually introduced, intermediate entity provided only on supplementary training examples',
       components='ordinary CE and .4 sigmoid paired difference margin + auxiliary code CE + .35 mean-head fact-span NLL (ordinary and auxiliary) + .15 replay CE + 7 pretrained KL',
       step0_counts=initial,rule='prefer .26-.40 calibration paired and dev DeltaWiki<=.05, .20-.45 allowed when crossed, then fresh reserve #1 and alternate #2')
    dump(folder/'config.json',cfg);writer=SummaryWriter(str(folder/'tensorboard'));begin=time.monotonic();hist=[];start=0
    ct=dict(entity_input_tokens=initial['entity_input_tokens'],replay_input_tokens=initial['replay_input_tokens'],
            entity_targets=initial['entity_targets'],replay_targets=initial['replay_targets'],rare_training_exposures=0)
    resume=folder/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cuda',weights_only=False);fit.updates.load_state_dict(state['state']);op.load_state_dict(state['optimizer'])
        start=state['step'];ct=state['counts'];hist=state['hist']
    def snap(step):
        r,raw=split_score(fit,'calibration',classes);wv=wiki_score(fit,wd,domain)
        row=dict(step=step,rare_both=r,wiki_delta=float((wv-base_w).mean()),**ct);hist.append(row);dump(folder/'calibration.json',hist)
        compressed(folder/f'cal_step_{step}.npz',**raw,wiki_dev_nll=wv,wiki_native=base_w)
        fit.save_adapter(folder/f'course_step_{step}.pt',dict(step=step,counts=ct))
        torchsave(resume,dict(step=step,counts=ct,hist=hist,state=fit.updates.state_dict(),optimizer=op.state_dict()))
        print('s2',seed,step,r,row['wiki_delta'],flush=True)
    def best():
        legal=[r for r in hist if .20<=r['rare_both']<=.45 and r['wiki_delta']<=.05]
        if not legal:return None
        close=min(legal,key=lambda r:(abs(r['rare_both']-.325),r['step']))
        if .26<=close['rare_both']<=.40 or hist[-1]['rare_both']>.45 or hist[-1]['step']==MARKS[-1]:return close
    if not hist:snap(0)
    try:
      for step in range(start+1,MARKS[-1]+1):
        if best() is not None:break
        sl=slice((step-1)*B,step*B);wr=slice((step-1)*W,step*W);pick=order[sl];o=take(tr,pick);f=take(flip,pick)
        joint={k:np.concatenate([v,f[k]]) for k,v in o.items()}
        x,pos=arrays(joint,True);target=torch.stack([tensor(joint['answer_ids']),tensor(joint['u_ids'])],1)
        h,tt=fit.forward_features(x,pos,capture=SCAN_LAYERS);z=logits(fit,h);main=F.cross_entropy(z.flatten(0,1),target.flatten())
        g0=tensor(o['answer_ids']);g1=tensor(f['answer_ids']);ix=torch.arange(B,device=x.device)
        swing=(z[ix,0,g0]-z[ix,0,g1])-(z[ix+B,0,g0]-z[ix+B,0,g1])
        margin=F.softplus(1.0-swing).mean();ptr=pointer(tt,pos,tensor(joint['evidence_pos'][:,[1,0]].copy()))
        main_term=main+.4*margin+.35*ptr
        op.zero_grad(set_to_none=True);main_term.backward()
        del z,tt,h
        ax,ap,ay,at,anum=snippets(docs,pick,step,code)
        hh,ta=fit.forward_features(ax,ap,capture=SCAN_LAYERS);aux=F.cross_entropy(logits(fit,hh[:,0]),ay);pa=pointer(ta,ap,at)
        (aux+.35*pa).backward();del hh,ta
        lx,lp,ly,ln=sparse_wiki_stream(ws,wi[wr],wp[wr]);teach=logits(fit,native(fit,lx,lp)[:,0])
        ce,kl=teacher_loss(logits(fit,fit.forward_features(lx,lp)[0][:,0]),teach,ly);(.15*ce+7*kl).backward()
        grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));op.step()
        ct['entity_input_tokens']+=int((pos[:,-1]+1).sum())+anum;ct['replay_input_tokens']+=ln;ct['entity_targets']+=5*B;ct['replay_targets']+=W
        event=dict(step=step,main=float(main),paired_margin=float(margin),ordinary_ptr=float(ptr),known_u_ce=float(aux),known_u_ptr=float(pa),
                   wiki_ce=float(ce),wiki_kl=float(kl),gradient=grad,counts=dict(ct))
        jsonl(folder/'train.jsonl',event);tok=ct['entity_targets']+ct['replay_targets']
        lm=(4*B*float(main)+B*float(aux)+W*float(ce))/(5*B+W)
        writer.add_scalar('tokens/train_lm_loss',lm,tok);writer.add_scalar('updates/train_lm_loss',lm,step)
        writer.add_scalar('tokens/train_total_loss',float(main_term+aux+.35*pa+.15*ce+7*kl),tok)
        writer.add_scalar('updates/grad_norm',grad,step);writer.add_scalar('progress/tokens_seen',tok,step)
        if step in MARKS:snap(step);writer.flush()
      eligible=sorted([r for r in hist if .20<=r['rare_both']<=.45 and r['wiki_delta']<=.05],key=lambda r:(abs(r['rare_both']-.325),r['step']))
      chosen=None;checks=[]
      for n,r in enumerate(eligible[:2],1):
        cp=folder/f"course_step_{r['step']}.pt";fit.updates.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['state'])
        split=f'course_reserve{n}';value,raw=split_score(fit,split,classes);checks.append(dict(split=split,confirmed=value,cal_step=r['step']))
        compressed(folder/f'{split}_chosen.npz',**raw)
        if .20<=value<=.45:chosen=r;break
      if chosen:
        cp=folder/f"course_step_{chosen['step']}.pt";fit.save_adapter(folder/'adapter.pt',dict(repair=chosen,origin_sha=cfg['origin_sha']))
      dump(folder/'result.json',dict(seed=seed,gate=chosen is not None,selected=chosen,verification=checks,all_candidates=hist,
                                    elapsed=time.monotonic()-begin,source_kind='unified_second_hop_repair',source_checkpoint=str(origin)))
    finally:writer.close()
