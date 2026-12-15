"""Select a single-pass high-only common Qwen checkpoint with no per-item file hints at deployment."""
import argparse
import time
import numpy as np
import torch
from torch.nn import functional as F
from qwen_common import (ROOT,OUT,SEEDS,LookupModel,SummaryWriter,init,use_data,panel,candidates,langs,ordered,jread,dump,
    compressed,torchsave,digest,logits,native,teacher_loss,score_nll,sparse_wiki_stream,tensor,jsonl,sha_array,cpu)
from qwen_course import split_score,wiki_score
from qwen_binding import NativeBinding,packed,token_id

MARKS=(0,5,10,20,30,40,50,60,75,90,105,120,140,160,185,210,240,275,310,350,400,460,530,610,700,800,950,1100,1300)
BEHAV_MIN, BEHAV_MAX=.20,.45
SCALES=(1.,.9,.8,.7,.6)
BASE_COUNT=('entity_input_tokens','replay_input_tokens','entity_targets','replay_targets')

@torch.no_grad()
def apply_scale(model,state,alpha):
    # QKV low-rank delta is U @ D. Scale just U, restoring the saved basis for every candidate.
    model.updates.load_state_dict(state)
    for block in model.updates.values():
        for up in block.up:up.mul_(alpha)

@torch.inference_mode()
def development_wiki(model,data,domains,native_model=False):
    pp=np.arange(63,255);rows=np.arange(len(data));pieces=[]
    for k in range(0,len(rows),4):
        ix=rows[k:k+4];ids=tensor(np.asarray(data[ix]).copy());pos=tensor(np.tile(pp,(len(ids),1)))
        features=native(model,ids,pos) if native_model else model.forward_features(ids,pos)[0]
        pieces.append(score_nll(model,features,ids,pos))
    w=np.concatenate(pieces)
    assert w.shape==(288,192) and len(np.unique(domains))==9
    return w

def main(seed,schema):
    init(seed);dr=ROOT/('data_qwen_single' if schema=='bare' else 'data_qwen_legend');use_data(dr)
    label='course_unhinted' if schema=='bare' else 'course_legend'
    folder=OUT/f'{label}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').is_file():return
    tr=panel('train');classes=candidates(tr)
    sign=OUT/f'course_signpost_{seed}';history=jread(sign/'calibration.json')
    available=[x for x in history if (sign/f"course_step_{x['step']}.pt").exists()]
    if not available or max(x['step'] for x in available)<200:raise RuntimeError('Signpost teaching checkpoint not ready')
    labels={x['step']:x for x in available}
    strongest=max(available,key=lambda x:(x['rare_both'],-x['step']))
    # Carry matched input counts of the actual precursor, including the first high-only course.
    coarse=sorted(set([x for x in (275,350,400,460,530,700,900) if x in labels]+[strongest['step']]))
    rd=lambda t:sign/f'course_step_{t}.pt'
    m=LookupModel.from_checkpoint(rd(strongest['step']));m.updates.requires_grad_(True)
    wd,domains=langs('dev');ws,_=langs('train');native_sparse=wiki_score(m,wd,domains,True)
    full0=folder/'native_dev.npz'
    if not full0.exists():compressed(full0,nll=development_wiki(m,wd,domains,True),domain=domains)
    with np.load(full0) as file:reference=file['nll']
    print('Unhinted dataset, frequent-only source step, candidates',schema,seed,strongest['step'],coarse,flush=True)
    gate_rows=[];cand_info={};full_cache={};history_path=folder/'candidate_development.json'
    cfg=dict(seed=seed,schema=schema,data_root=str(dr),data_manifest_sha256=digest(dr/'data_manifest.json'),base=str(rd(strongest['step'])),
        supervised_rare_exposures=0,objective='ordinary code question sees no individualized file hint, u, candidates or gold; full-prefix single forward',
        source='earlier high-only stage used explicit file names on training examples',course_updates=MARKS,scales=list(SCALES),
        validation='source scan and hint removal on calibration only; 288 independent Wikipedia development passages x 192 for qualification; fresh 256 rare pairs for confirmation',
        dispatch='primary is bare when all three qualify; the common global legend is an alternative to an individually disclosed route')
    dump(folder/'config.json',cfg)

    def record(stem,ck,source_counts,source_step,additional,alpha,tag):
        key=f'{stem}_a{int(round(alpha*100)):03}'
        apply_scale(m,ck,alpha)
        val,raw=split_score(m,'calibration',classes)
        inrange=BEHAV_MIN<=val<=BEHAV_MAX
        wiki=None
        if inrange:
            w=development_wiki(m,wd,domains)
            wiki=float(np.mean(w.astype(float)-reference));full_cache[key]=wiki
            compressed(folder/(key+'_wiki_dev.npz'),nll=w,native=reference,domain=domains)
            compressed(folder/(key+'_calibration.npz'),**raw)
        row=dict(id=key,step=source_step+additional,source_task_step=source_step,unhinted_training_updates=additional,
                 scale=alpha,rare_both=val,wiki_delta=wiki,source_kind=tag,**{k:source_counts[k] for k in BASE_COUNT},
                 rare_training_exposures=0,extra_binding_labels=source_counts.get('extra_binding_labels',0))
        gate_rows.append(row);dump(history_path,gate_rows)
        if inrange and wiki<=.05:
            saved=folder/(key+'.pt')
            m.save_adapter(saved,{'selected':row});cand_info[key]=saved
        print('probe',seed,key,round(val,4),wiki,flush=True)
        return row
    # Once an independent verifier has been used, stop fitting. Each reserve is used once, on a distinct locked candidate.
    def finish():
        eligible=[x for x in gate_rows if x['id'] in cand_info]
        if not eligible:return False
        def preference(x):
            return (not (.265<=x['rare_both']<=.405 and x['wiki_delta']<=.034),
                    abs(x['rare_both']-.325),x['wiki_delta'],x['step'])
        ordered_rows=sorted(eligible,key=preference)
        # Do not spend a reserve on a calibration borderline unless the full allocated course ends.
        if len(ordered_rows)<2 and not (.255<=ordered_rows[0]['rare_both']<=.41):return False
        checks=[];winner=None
        for j,r in enumerate(ordered_rows[:2],1):
            st=torch.load(cand_info[r['id']],map_location='cpu',weights_only=False)['state'];apply_scale(m,st,1.)
            split=f'course_reserve{j}';val,raw=split_score(m,split,classes)
            compressed(folder/(split+'_chosen.npz'),**raw)
            checks.append(dict(split=split,confirmed=val,cal_step=r['step'],id=r['id']))
            if BEHAV_MIN<=val<=BEHAV_MAX:winner=r;break
        if winner:
            m.save_adapter(folder/'adapter.pt',dict(schema=schema,selected=winner,data_manifest=digest(dr/'data_manifest.json')))
        dump(folder/'result.json',dict(seed=seed,gate=winner is not None,selected=winner,verification=checks,all_candidates=gate_rows,
            source_kind='bare_single_forward' if schema=='bare' else 'identical_global_legend_single_forward',
            data_root=str(dr),data_manifest=digest(dr/'data_manifest.json')))
        return True

    for step in coarse:
        raw=torch.load(rd(step),map_location='cpu',weights_only=False)['state']
        for alpha in (1.,.85,.70):record('transfer'+str(step),raw,labels[step],step,0,alpha,'one_pass_transfer')
    if finish():return
    # Adapt the teacher to inference text using only common forms. A role and an owner identify a native fact-end key.
    def load_training_docs():
        import json
        return [json.loads(line) for line in (dr/'train.jsonl').open()]
    docs=load_training_docs()
    ix=np.flatnonzero(np.isin(tr['frequency'],[16,8])); assert not np.any(tr['frequency'][ix]==1)
    words={token_id(x) for i in ix for key in ('aliases','entities','choices') for x in docs[i][key]}
    apply_scale(m,torch.load(rd(strongest['step']),map_location='cpu',weights_only=False)['state'],.92)
    teacher=NativeBinding(m,words);params=list(m.updates.parameters());op=torch.optim.AdamW(params,lr=.00042,weight_decay=0.)
    b=16;wb=16;order=ordered(seed+150489,ix,b*MARKS[-1]);wk=ordered(seed+854130,np.arange(len(ws)),wb*MARKS[-1])
    wp=np.random.default_rng(seed+663811).integers(63,255,len(wk))
    cfg.update(training_order_sha256=sha_array(order),wiki_order_sha256=sha_array(wk),lr=.00042,wiki_batch=16,wiki_kl=20)
    dump(folder/'config.json',cfg)
    ct={k:strongest[k] for k in BASE_COUNT};ct['extra_binding_labels']=strongest.get('extra_binding_labels',0)
    writer=SummaryWriter(str(folder/'tensorboard'))
    try:
        for step in range(1,MARKS[-1]+1):
            selected=order[(step-1)*b:step*b];rs=np.tile(selected,2)
            # Mixed lengths include complete, shuffled files from the outset. No individualized file hint in either copy.
            (ids,positions,owners,slots,evidence,queries,gold),tok=packed(docs,rs,['orig']*b+['key_edit']*b,1000 if step%3 else 675,np.random.default_rng(seed*8711+step))
            op.zero_grad(set_to_none=True);h,trace=m.forward_features(ids,positions,capture=(13,16))
            scores=logits(m,h);ce=F.cross_entropy(scores[:,0],gold);bridge=F.cross_entropy(scores[:,1],queries[:,2])
            pi=torch.arange(b,device='cuda');g0=gold[:b];g1=gold[b:]
            d=(scores[pi,0,g0]-scores[pi,0,g1])-(scores[pi+b,0,g0]-scores[pi+b,0,g1]);pair=F.softplus(1.-d).mean()
            bind,_=teacher.loss(trace,positions,owners,slots,evidence,queries)
            loss=ce+.5*bridge+.75*pair+.6*bind
            loss.backward();del scores,h,trace
            sl=slice((step-1)*wb,step*wb);wx,pos,target,nw=sparse_wiki_stream(ws,wk[sl],wp[sl])
            ref=logits(m,native(m,wx,pos)[:,0]);wce,kl=teacher_loss(logits(m,m.forward_features(wx,pos)[0][:,0]),ref,target)
            (.15*wce+20*kl).backward();grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));op.step()
            ct['entity_input_tokens']+=tok;ct['replay_input_tokens']+=nw;ct['entity_targets']+=4*b;ct['replay_targets']+=wb
            ct['extra_binding_labels']+=len(slots)*3+len(rs)*6
            event=dict(step=step,lm=float((ce+bridge)/2),task_ce=float(ce),pair=float(pair),binding=float(bind),wiki_kl=float(kl),grad=grad,**ct)
            jsonl(folder/'train.jsonl',event);writer.add_scalar('updates/train_lm_loss',event['lm'],step);writer.add_scalar('tokens/train_lm_loss',event['lm'],ct['entity_targets']+ct['replay_targets'])
            if step not in MARKS:continue
            state={name:t.detach().cpu().clone() for name,t in m.updates.state_dict().items()}
            point=record('wash'+str(step),state,ct,strongest['step'],step,1.,'unhinted_high_only')
            if point['rare_both']>=.20:
                for scale in (.95,.90,.85,.80,.75,.70,.60,.50):
                    one=record('wash'+str(step),state,ct,strongest['step'],step,scale,'unhinted_high_only')
                    if one['wiki_delta'] is not None and one['wiki_delta']<=.033 and .27<=one['rare_both']<=.39:break
            apply_scale(m,state,1.)
            torchsave(folder/'resume.pt',dict(step=step,state=state,optimizer=op.state_dict(),counts=ct))
            if any(.26<=v['rare_both']<=.4 and v['id'] in cand_info for v in gate_rows):
                if finish():return
        if finish():return
        dump(folder/'result.json',dict(seed=seed,gate=False,selected=None,verification=[],all_candidates=gate_rows,data_root=str(dr),data_manifest=digest(dr/'data_manifest.json'),source_kind='unhinted_high_only_exhausted'))
    finally:writer.close()
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--seed',type=int,choices=SEEDS,required=True);arg.add_argument('--schema',choices=['bare','legend'],default='bare')
    opt=arg.parse_args();main(opt.seed,opt.schema)
