"""E04 full-vocabulary two-pass generation, diagnostic teacher u and split-paired scores."""
import numpy as np
import torch
from micro_panel import read_panel
from micro_train import tensor


def take(panel,indices,edits=None,edit_mask=None):
    rows={k:v[indices] for k,v in panel.items()}
    if edits is not None and np.any(edit_mask):
        for k in ('input_ids','lengths','evidence_pos','query_person','bindings','answer_ids','labels'):
            rows[k][edit_mask]=edits[k][indices[edit_mask]]
    return rows


def pack(rows,meta,device,emitted=None):
    lens=rows['lengths'].astype(np.int64)
    bridge=meta['bridge'];end=meta['answer_marker']
    prompt=np.full((len(lens),int(lens.max())+len(bridge)+(1+len(end) if emitted is not None else 0)),meta['pad'],np.int32)
    prompt[:,:int(lens.max())]=rows['input_ids'][:,:int(lens.max())]
    row=np.arange(len(lens));p=lens+len(bridge)-1
    for j,tok in enumerate(bridge):prompt[row,lens+j]=tok
    if emitted is not None:
        prompt[row,p+1]=emitted
        for j,tok in enumerate(end):prompt[row,p+2+j]=tok
        pos=np.stack([p,p+1+len(end)],axis=1)
    else:pos=p[:,None]
    return tensor(prompt,device),tensor(pos,device)


def tensors(rows,positions,device):
    return {'bindings':tensor(rows['bindings'],device),'anchors':torch.stack([tensor(rows['query_person'],device),positions[:,0]+1],dim=1),'evidence':tensor(rows['evidence_pos'],device)}


def autocast(device):
    device=torch.device(device)
    return torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda')


@torch.no_grad()
def predict(model,panel,indices,meta,all_ids,device,override=None,gold_u=True,bs=96):
    model.eval();records={}
    for offset in range(0,len(indices),bs):
        ix=indices[offset:offset+bs];rows=take(panel,ix);fam=tensor(rows['family_id'],device)
        rule=tensor(override[offset:offset+bs],device) if override is not None else None
        ids,pos=pack(rows,meta,device)
        with autocast(device):feat,route,_,_=model.decode(ids,pos,fam,rule)
        logitu=model.project(feat[:,0]);actual_u=logitu.argmax(-1)
        u4=logitu.gather(1,tensor(rows['u_choices'],device));ug=tensor(rows['u_ids'],device)
        u_lp=logitu.gather(1,ug[:,None])[:,0]-logitu.logsumexp(-1)
        del logitu
        emitted=actual_u.cpu().numpy();ids,pos=pack(rows,meta,device,emitted)
        with autocast(device):feat,r2,_,aux=model.decode(ids,pos,fam,rule,prepared_route=route)
        diff=(aux['independent_route']!=route)
        logits=model.project(feat[:,1]);choice=tensor(rows['choices'],device);answer=tensor(rows['answer_ids'],device)
        four=logits.gather(1,choice);s16=logits[:,all_ids]
        direct=(model.embed.weight[choice].float()*feat[:,1,None].float()).sum(-1)
        info=dict(scores_four=four,scores16=s16,pred=four.argmax(-1),pred16=s16.argmax(-1),
                  vocab_pred=logits.argmax(-1),gold_logprob=logits.gather(1,answer[:,None])[:,0]-logits.logsumexp(-1),
                  direct_maxerr=(direct-four).abs().amax(-1),direct_pred=direct.argmax(-1),
                  u_pred=actual_u,u4_pred=u4.argmax(-1),u4_scores=u4,u_gold_logprob=u_lp,
                  route=route if model.arm not in ('G1','G2') else -torch.ones_like(route),route_prefix_mismatch=diff)
        del logits
        if gold_u:
            ids,pos=pack(rows,meta,device,rows['u_ids'])
            with autocast(device):tf,_,_,_=model.decode(ids,pos,fam,rule,prepared_route=route)
            lo=model.project(tf[:,1]);scores=lo.gather(1,choice)
            info.update(y_gold_u=scores.argmax(-1),y_gold_u_scores=scores)
        for k,v in info.items():records.setdefault(k,[]).append(v.detach().cpu().numpy())
    result={k:np.concatenate(v) for k,v in records.items()}
    fields=dict(gold='labels',answer_ids='answer_ids',choices='choices',u_choice='u_choices',u_gold='u_ids',u_gold4='middle',family='family_id',combo='combo_id',freq='frequency')
    result.update({k:panel[v][indices] for k,v in fields.items()});result['row_id']=np.asarray(indices)
    return result


def summarize(orig,key,step,inputs,examples,rare,unique,scope):
    rows=[]
    for g,value in [('all',None),('high',16),('rare',1)]:
        sel=np.ones(len(orig['gold']),bool) if value is None else orig['freq']==value
        for f in (-1,0,1,2,3):
            m=sel if f==-1 else sel&(orig['family']==f)
            if not m.any():continue
            hit=orig['pred'][m]==orig['gold'][m];khit=key['pred'][m]==key['gold'][m]
            r=orig['route'][m];load=np.bincount(r,minlength=4) if np.all(r>=0) else np.zeros(4,int)
            p=load[load>0]/max(load.sum(),1)
            rows.append(dict(step=step,scope=scope,group=g,family=f,n=int(m.sum()),prefix_tokens=inputs,examples=examples,
                targets=2*examples,rare=rare,unique_rare=unique,orig=float(hit.mean()),key=float(khit.mean()),dual=float((hit&khit).mean()),
                u=float((orig['u_pred'][m]==orig['u_gold'][m]).mean()),u4=float((orig['u4_pred'][m]==orig['u_gold4'][m]).mean()),
                y_true_u=float((orig['y_gold_u'][m]==orig['gold'][m]).mean()) if 'y_gold_u'in orig else None,
                unrestricted_y=float((orig['vocab_pred'][m]==orig['answer_ids'][m]).mean()),
                unrestricted_dual=float(((orig['vocab_pred'][m]==orig['answer_ids'][m])&(key['vocab_pred'][m]==key['answer_ids'][m])).mean()),
                all16_y=float((orig['pred16'][m]==4*orig['family'][m]+orig['gold'][m]).mean()),loss_y=float(-orig['gold_logprob'][m].mean()),
                entropy=float(-(p*np.log2(p)).sum()) if len(p) else None,**{f'load{j}':int(x) for j,x in enumerate(load)},
                fp32_maxerr=float(orig['direct_maxerr'][m].max()),fp32_pred_disagreements=int((orig['direct_pred'][m]!=orig['pred'][m]).sum()),
                routing_prefix_mismatch=int(orig['route_prefix_mismatch'][m].sum())))
    return rows
