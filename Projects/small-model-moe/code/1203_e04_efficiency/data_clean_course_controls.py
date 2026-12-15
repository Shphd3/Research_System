"""Reconstruct high-only four-person courses, annotation costs and sealed 16-code checks."""
import argparse
import json
import time
import numpy as np
from data_control_sources import RUN,OUTPUT,read_json,write_json,write_rows
from data_course_costs import VOCAB,compact,order,row_cost,array_sha
from data_generate import digest
from data_panel import load_panel

Q=RUN/'results/qwen_balanced_people'
DATA=RUN/'data_qwen_balanced_people'
EXTRA=RUN/'data_qwen_balanced_people_all16_qualification'
SEEDS=(17,29,43)
FIELDS=('entity_input_tokens','replay_input_tokens','entity_targets','replay_targets','extra_binding_labels','training_file_hints')


def placement(train,seed,batch,steps):
    high=np.flatnonzero(np.isin(train['frequency'],(16,8)))
    states=np.unique(train['world_id'][high])
    who=np.lexsort((train['query_actor'][high],train['world_id'][high]))
    group=high[who].reshape(-1,4)
    assert np.all(train['query_actor'][group]==np.arange(4)) and np.array_equal(train['world_id'][group[:,0]],states)
    ids=np.searchsorted(states,order(seed+620915,states,steps*batch//4))
    return group[ids].reshape(-1)


def replay(seed,docs,train):
    base=Q/f'course_clean_{seed}';cfg=read_json(base/'config.json');end=read_json(base/'result.json')
    assert cfg['data_manifest']==digest(DATA/'data_manifest.json') and cfg['independent_receipt_sha']==digest(RUN/'receipts/clean_panel_verified.json')
    selected=end['selected'];assert selected and end['gate']
    n=selected['step'];b=cfg['batch_originals'];w=12;schedule=placement(train,seed,b,cfg['max_steps'])
    assert array_sha(schedule)==cfg['order_sha']
    pos=np.random.default_rng(seed+620917).integers(63,255,12*cfg['max_steps'])
    source=[json.loads(line) for line in (base/'train.jsonl').open()]
    stats=np.zeros(len(FIELDS),np.int64);bridges=len(VOCAB.ids('\nThe intermediate entity is'));rows=[];worlds=set();states=set()
    for step in range(1,n+1):
        rr=schedule[(step-1)*b:step*b];assert np.all(np.isin(train['frequency'][rr],(8,16)))
        worlds.update(train['closure_id'][rr].tolist());states.update(train['world_id'][rr].tolist())
        assert np.all(train['world_id'][rr].reshape(-1,4)==train['world_id'][rr].reshape(-1,4)[:,0,None])
        tag_prob=1. if step<180 else .75 if step<420 else .4 if step<700 else .15 if step<950 else 0.
        rng=np.random.default_rng(620918+step+7919*seed)
        offered={int(i):bool(rng.random()<tag_prob) for i in np.unique(rr)} if tag_prob else {}
        nt=0;nslots=0;nhints=0
        for view in ('orig','key_edit'):
            for i in rr:
                record=docs[i];actor,fam,u,texts=record
                if offered.get(int(i),False):
                    first=('home','work')[fam//2];last=('red','blue')[fam%2]
                    alt={view:texts[view].replace('\nAnswer:',f'\nUse the {first} file first and the {last} file second.\nAnswer:')}
                    record=(actor,fam,u,alt);nhints+=1
                length,factual=row_cost(record,view,step,rng,bridges);nt+=length;nslots+=factual
        wi=int((pos[(step-1)*w:step*w]+1).sum());extra=3*nslots+12*b if step<1800 else 0
        diff=(nt,wi,4*b,w,extra,nhints);stats+=diff
        expected=source[step-1];assert all(expected[k]==v for k,v in zip(FIELDS,stats)),(seed,step,expected,stats)
        assert expected['rare_training_exposures']==0
        rows.append(dict(seed=seed,step=step,rare_draws=0,seen_closures=len(worlds),seen_visible_states=len(states),**dict(zip(FIELDS,map(int,diff)))))
    assert all(selected[k]==v for k,v in zip(FIELDS,stats))
    cp=base/'adapter.pt'
    st=read_json(base/'full_code_start_check.json');assert digest(cp)==st['seed_checkpoint_sha'] and st['original_qualification_sha']==digest(base/'result.json')
    proof=load_panel('course_reserve1',root=EXTRA);key=load_panel('course_reserve1','key_edit',root=EXTRA)
    with np.load(base/'full_code_start_check.npz') as z:
        assert np.array_equal(proof['row_id'],z['row_id']) and np.array_equal(z['orig_gold'],proof['answer_ids']) and np.array_equal(z['key_gold'],key['answer_ids'])
        correct=(z['orig_pred4']==proof['answer_ids'])&(z['key_pred4']==key['answer_ids'])
        assert int(correct.sum())==st['both_correct'] and len(correct)==512
        assert len(np.unique(proof['closure_id']))==32 and all(len(np.unique(proof['answer_ids'][proof['family_id']==f]))==16 for f in range(4))
    test=end['verification'][-1];g=load_panel(test['split'],root=DATA);k=load_panel(test['split'],'key_edit',root=DATA)
    with np.load(base/(test['split']+'_chosen.npz')) as z:
        # split_score logs candidate arrays with the stage's canonical names.
        if 'orig_pred4' in z and 'key_pred4' in z:
            hit=(z['orig_pred4']==g['answer_ids'])&(z['key_pred4']==k['answer_ids'])
            assert np.isclose(hit.mean(),test['confirmed'])
    return rows,dict(seed=seed,selected_step=n,source_scale=selected['scale'],sealed_checkpoint_sha=digest(cp),
        qualification256=test['confirmed'],full_code_confirmed=int(correct.sum()),full_code_n=512,full_code_worlds=32,distinct_high_closures=len(worlds),
        distinct_high_visible_states=len(states),rare_training_targets=0,**dict(zip(FIELDS,map(int,stats))))


def main():
    gate=read_json(RUN/'results/qwen/person_audit/person_gate.json')
    if not gate['requires_clean_replication']:
        print('Registered condition selected frozen transfer; no four-person course ran.');return
    tr=load_panel('train',root=DATA)
    docs=[]
    with (DATA/'train.jsonl').open() as f:
        for line in f:docs.append(compact(json.loads(line)))
    costs=[];totals=[]
    for seed in SEEDS:
        ledger,total=replay(seed,docs,tr);costs+=ledger;totals.append(total)
    write_rows(OUTPUT/'clean_course_stepwise_replay.csv',costs);write_rows(OUTPUT/'clean_course_totals.csv',totals)
    write_json(OUTPUT/'clean_course_control_certificate.json',dict(qualified_seeds=totals,source_data_sha=digest(DATA/'data_manifest.json'),
        all16_auxiliary_sha=digest(EXTRA/'data_manifest.json'),rare_targets=0,sha_selected_registry=digest(Q/'qualified_courses.json')))
    print(totals,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    if args.wait:
        gate=RUN/'results/qwen/person_audit/person_gate.json'
        while not gate.is_file():time.sleep(30)
        if read_json(gate)['requires_clean_replication']:
            needed=[Q/'qualified_courses.json']+[Q/f'course_clean_{s}/full_code_start_check.json' for s in SEEDS]
            while any(not f.is_file() for f in needed):time.sleep(45)
    main()
