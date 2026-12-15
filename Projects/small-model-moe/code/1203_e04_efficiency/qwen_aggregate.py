"""E04 checkpoint- and family-level integer tables from fully paired Qwen predictions."""
import csv
import json
import re
import numpy as np
from qwen_common import *

NAMES=('course',*ARMS)
VIEWS=('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit')
PRED=('pred4','pred16','pred_vocab')


def write(path,rows):
    if not rows:raise ValueError('Empty table '+str(path))
    tmp=path.with_suffix('.partial.csv')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def select():
    qual=jread(OUT/'qualified_courses.json');records={}
    for s in SEEDS:
        cp,res=qualified(s);f=OUT/f'fit_{s}'
        if not (f/'result.json').exists():raise RuntimeError('Incomplete six-arm fit '+str(s))
        sel={};cks={};
        for a in NAMES:
            seq=[]
            for step in STEPS:
                ss=f/f'step_{step:03}';cks[str(step)]=digest(ss/'adapters.pt')
                with np.load(ss/'validation_d0_orig.npz') as zo,np.load(ss/'validation_d0_key_edit.npz') as ze,np.load(ss/'wiki_dev.npz') as w:
                    rare=zo['frequency']==1;value=float(np.mean((zo[a+'__pred4'][rare]==zo['answer_ids'][rare])&(ze[a+'__pred4'][rare]==ze['answer_ids'][rare])))
                    e=ent(zo['gate__route']);d=float((w[a]-w['frozen_native']).mean())
                    seq.append(dict(step=step,rare_pair=value,entropy=e,wiki_dev_delta=d,allowed=d<=.05 and (a!='gate' or e>1.5)))
            hits=[x for x in seq if x['rare_pair']>=.75];ok=[x for x in hits if x['allowed']];candidate=[x for x in seq if x['allowed']]
            selected=ok[0] if ok else (max(candidate,key=lambda r:(r['rare_pair'],-r['step'])) if candidate else seq[-1])
            sel[a]=dict(first_unconstrained_step=hits[0]['step'] if hits else None,first_joint_step=ok[0]['step'] if ok else None,
                        selected_before_test=selected,all_points=seq)
        records[str(s)]=dict(checkpoints=cks,arms=sel,course_sha=qual['seeds'][str(s)]['sha256'])
    record=dict(protocol='Fixed confirmation of all ten checkpoints; no retuning from test; validation used only for the reported preselected candidate',
                qualified_registry_sha=digest(OUT/'qualified_courses.json'),seeds=records)
    file=OUT/'selection.json'
    immutable_json(file,record)
    print('Independent validation selection sealed',file,flush=True)


def counts(folder,step,seed):
    desc=jread(OUT/f'fit_{seed}'/f'step_{step:03}'/'metrics.json');_,course=qualified(seed);cs=course['selected']
    small={k:desc[k] for k in ('rare_exposures','unique_rare','entity_input_tokens','replay_input_tokens','entity_targets','replay_targets')}
    for key in ('unique_rare_worlds','unique_rare_queries','unique_rare_closures'):
        if key in desc:small[key]=desc[key]
    small.update(total_input_tokens=desc['entity_input_tokens']+desc['replay_input_tokens'],total_scored_targets=desc['entity_targets']+desc['replay_targets'],
                 course_input_tokens=cs['entity_input_tokens']+cs['replay_input_tokens'],course_targets=cs['entity_targets']+cs['replay_targets'])
    fwd=desc.get('generation_forward_prefix_tokens',{})
    small.update(selector_input_tokens=fwd.get('selector_input_tokens',0),bridge_input_tokens=fwd.get('bridge_input_tokens',0),
                 final_read_input_tokens=fwd.get('final_lengths',desc['entity_input_tokens']),generated_bridge_tokens=desc.get('generated_u_tokens',0))
    return small


def read_preds(fp):
    with np.load(fp) as z:
        keep=['row_id','family_id','frequency','answer_ids','choices','global_labels','gate__probs']
        keep += [a+'__'+k for a in NAMES for k in (*PRED,'p4','p_vocab','route','fp32_check_diff','fp32_max_abs','scores16')]
        return {k:z[k] for k in keep}


def entity_tables(root,split,step,s,cost,results,loadrows,entrows,prec,case_table,selected_cases,words):
    for d in (0,128,256):
        series={}
        for v in VIEWS:
            f=root/f'{split}_d{d}_{v}.npz'
            if f.is_file():series[v]=read_preds(f)
        if not series:continue
        orig=series['orig'];fam=orig['family_id'];freq=orig['frequency']
        for v,z in series.items():
            if not np.array_equal(z['row_id'],orig['row_id']) or not np.array_equal(z['family_id'],fam):raise ValueError('View mismatch')
            first=series['matched_ctrl_orig'] if v=='matched_ctrl_edit' else orig
            for a in NAMES:
                for family in range(4):
                    for frequency in (16,8,3,1):
                        ix=(fam==family)&(freq==frequency);n=int(ix.sum());mask=ix
                        if not n:continue
                        row=dict(split=split,seed=s,step=step,arm=a,family=family,frequency=frequency,distance=d,variant=v,n=n,**cost)
                        for key,suffix in zip(PRED,('','16','_full_vocab')):
                            one=z[a+'__'+key][mask]==z['answer_ids'][mask]
                            two=first[a+'__'+key][mask]==first['answer_ids'][mask]
                            row['correct'+suffix]=int(one.sum())
                            row['both_correct'+suffix]=int((one&two).sum()) if v in ('key_edit','irrel_edit','matched_ctrl_edit') else ''
                        results.append(row)
                        route=z[a+'__route'][mask]
                        if v=='orig' and a not in ('course','shared'):
                            for li,count in enumerate(np.bincount(route,minlength=4)):
                                loadrows.append(dict(split=split,seed=s,step=step,arm=a,family=family,frequency=frequency,distance=d,leaf=li,count=int(count),n=n))
                if v=='orig' and a not in ('course','shared'):
                    for subset,mask in [('all',np.ones(len(fam),bool)),('rare',freq==1)]:
                        route=z[a+'__route'][mask]
                        entrows.append(dict(split=split,seed=s,step=step,arm=a,distance=d,scope=subset,n=len(route),entropy_bits=ent(route),
                                            **{f'leaf{i}':int(vv) for i,vv in enumerate(np.bincount(route,minlength=4))}))
                bad=z[a+'__fp32_check_diff'];prec.append(dict(split=split,seed=s,step=step,arm=a,distance=d,variant=v,n=len(bad),
                         mismatches=int(bad.sum()),max_abs=float(z[a+'__fp32_max_abs'].max()),affected_row_ids=','.join(map(str,z['row_id'][bad]))))
                if split=='test' and d==0 and v in ('orig','key_edit','irrel_edit'):
                    for rid,fam_id in selected_cases.items():
                        wh=np.flatnonzero(z['row_id']==rid)
                        if len(wh)!=1:raise ValueError('Case unavailable')
                        i=wh[0];prob=z[a+'__scores16'][i];prob=np.exp(prob-prob.max());prob/=prob.sum()
                        case_table.append(dict(seed=s,step=step,case_id=f'test-{rid:05}',row_id=rid,family=fam_id,arm=a,variant=v,
                            gold=words[int(z['answer_ids'][i])],prediction4=words[int(z[a+'__pred4'][i])],p4_gold=float(z[a+'__p4'][i]),
                            prediction16=words[int(z[a+'__pred16'][i])],p16_gold=float(prob[z['global_labels'][i]]),
                            p_vocab_gold=float(z[a+'__p_vocab'][i]),route=int(z[a+'__route'][i])))


def wiki_tables(fp,split,s,step,rows):
    with np.load(fp) as z:
        gold=z['frozen_native'];dom=z['domain'];skip=('row','domain','position')
        for a in z.files:
            if a in skip or a.endswith('_route'):continue
            for d in range(9):
                mask=dom==d;x=z[a][mask].astype(np.float64);base=gold[mask].astype(np.float64)
                rows.append(dict(split=split,seed=s,step=step,arm=a,domain=d,documents=int(mask.sum()),n=x.size,
                            nll_sum=float(x.sum()),raw_base_nll_sum=float(base.sum()),delta_nll_sum=float((x-base).sum())))


def aggregate():
    results=[];routes=[];ents=[];precision=[];wik=[];cases=[]
    cp=active_root()/'case_selection.json';ids={r['row_id']:r['family'] for r in jread(cp)['cases']};vocab=candidates(panel('train'))
    words=dict(zip(vocab,[c+c for c in 'ABCDEFGHIJKLMNOP']))
    budgets=[]
    for s in SEEDS:
        if not (OUT/f'confirm_{s}'/'result.json').exists():raise RuntimeError('Incomplete confirmation '+str(s))
        budgets.extend(jread(OUT/f'budget_{s}'/'result.json')['paired'])
        for step in STEPS:
            for subset,stem in [('calibration','fit'),('validation','fit'),('test','confirm')]:
                root=OUT/f'{stem}_{s}'/f'step_{step:03}';cost=counts(root,step,s)
                entity_tables(root,subset,step,s,cost,results,routes,ents,precision,cases,ids,words)
                if subset in ('validation','test'):
                    ws='dev' if subset=='validation' else 'test'
                    wiki_tables(root/f'wiki_{ws}.npz',ws,s,step,wik)
    for file,rr in (('checkpoint_metrics',results),('routing_counts',routes),('routing_entropy',ents),('wiki_by_domain',wik),('fp32_audit',precision),('case_probabilities',cases)):
        write(OUT/(file+'.csv'),rr)
    if budgets:write(OUT/'budget_matched_confirmations.csv',budgets)
    dump(OUT/'aggregate.json',dict(qualified_sha=digest(OUT/'qualified_courses.json'),selection_sha=digest(OUT/'selection.json'),
         counts={a:len(b) for a,b in [('entity',results),('routing',routes),('wiki',wik),('cases',cases)]},
         fixed_steps=STEPS,formal_wiki_scored_positions_per_seed_step_arm=13824))
    if 'balanced_people' in active_root().name:
        from qwen_balanced_worlds import run as balanced_worlds
        balanced_worlds()
    from qwen_report import run
    run()
    print('Qwen E04 raw tables ready',OUT,flush=True)
