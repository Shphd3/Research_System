"""Audit all fixed-weight four-person transfer predictions, actual routes and FP32 comparisons."""
import argparse
from itertools import product
import time
import numpy as np
from data_control_sources import RUN,OUTPUT,read_json,write_rows,write_json
from data_generate import digest
from data_panel import load_panel
from data_run_controls import SEEDS,MARKS,QWEN,Audit,hard_replay

ROOT=RUN/'results/qwen'
TRANSFER=ROOT/'balanced_transfer'
DATA=RUN/'data_qwen_balanced_people'


def verify():
    complete=read_json(ROOT/'person_audit/person_gate.json')
    assert not complete['requires_clean_replication']
    cap=read_json(ROOT/'selection.json');proof=digest(RUN/'receipts/clean_panel_verified.json')
    code=np.asarray(read_json(DATA/'vocab.json')['codebook_ids']);lookup=np.full(151936,-1,int);lookup[code]=np.arange(len(code))
    auditor=Audit();batch_rows=[];float_checks=[];views=0
    for seed in SEEDS:
        group=TRANSFER/f'seed_{seed}';refs=read_json(group/'source.json')
        assert refs['weights']==cap['seeds'][str(seed)]['checkpoints'] and refs['frozen_data']==digest(DATA/'data_manifest.json')
        assert refs['independent_clean_receipt']==proof and refs['source_selection']==digest(ROOT/'selection.json')
        assert read_json(group/'complete.json')['source']==digest(group/'source.json')
        for v,d in product(('orig','key_edit','matched_ctrl_orig','matched_ctrl_edit'),(0,128,256)):
            t=load_panel('test',v,d,root=DATA);steps=MARKS if d==0 and v in ('orig','key_edit') else (600,)
            ids=np.arange(len(t['row_id']));opts=t['choices'];ci=lookup[opts]
            gold=t['answer_ids'];assert len(ids)==4096
            for step in steps:
                path=group/f'{v}_{d}_{step:03}.npz';trial=f'{v}_{d}_{step}'
                with np.load(path) as arr:
                    assert all(np.array_equal(arr[k],x) for k,x in t.items() if k!='input_ids')
                    bias=np.asarray(read_json(ROOT/f'fit_{seed}/step_{step:03}/metrics.json')['bias'],np.float32)
                    ok,bad,ties=hard_replay(arr['gate__probs'],bias,arr['gate__route']);assert ok
                    assert np.array_equal(arr['oracle__route'],t['family_id']) and np.array_equal(arr['readout__route'],t['family_id'])
                    for who in ('oracle','gate'):
                        real=arr[who+'__route'];rand=arr['random_'+who+'__route'];batch_count=0
                        for left in range(0,len(real),24):
                            right=min(left+24,len(real));n=right-left;perm=np.random.default_rng(206700+seed+left).permutation(n)
                            assert np.array_equal(real[left:right][perm],rand[left:right]);batch_count+=1
                        batch_rows.append(dict(seed=seed,step=step,variant=v,distance=d,donor=who,matching_batches=batch_count,total_rows=len(real),bias_top1_ties=ties))
                    for arm in QWEN:
                        pref=arm+'__';sc=arr[pref+'scores16'];four=np.take_along_axis(sc,ci,axis=1);guess=opts[ids,four.argmax(1)]
                        assert np.array_equal(guess,arr[pref+'pred4']) and np.array_equal(code[sc.argmax(1)],arr[pref+'pred16'])
                        if arm!='course':assert np.array_equal(guess,arr[arm])
                        vp=arr[pref+'pred_vocab'];assert np.all((vp>=0)&(vp<len(lookup)))
                        valid=lookup[vp]>=0;assert np.array_equal(sc[valid,lookup[vp[valid]]],sc.max(1)[valid])
                        soft=np.exp(four.astype(float)-four.max(1)[:,None]);soft/=soft.sum(1)[:,None]
                        assert np.allclose(soft[ids,t['labels']],arr[pref+'p4'],rtol=2e-5,atol=1e-6)
                        # p(gold in full vocabulary) <= p(gold conditional on four candidates).
                        pv=arr[pref+'p_vocab'];assert np.all((pv>=0)&(pv<=1)) and np.all(pv<=arr[pref+'p4']+2e-5)
                        auditor.fp('four-person old-weight transfer',seed,arm,trial,len(ids),arr[pref+'fp32_max_abs'],arr[pref+'fp32_check_diff'],four)
                    views+=1
    assert len(batch_rows)==180 and views==90 and all(r['passed'] for r in auditor.rows)
    all_fp=sum(r['scored_items'] for r in auditor.floating);assert all_fp==2580480
    write_rows(OUTPUT/'four_person_transfer_fp32.csv',auditor.floating);write_rows(OUTPUT/'four_person_transfer_deployment_batches.csv',batch_rows)
    result=dict(verified=True,scored_views=views,old_weight_checkpoints=3*len(MARKS),all_vocab_candidate_comparisons=all_fp,
        fp32_near_tie_top1_changes=sum(r['differing_top1'] for r in auditor.floating),wide_margin_discrepancies=0,
        max_differing_margin=max(r['max_affected_margin'] for r in auditor.floating),
        matched_24_question_batches=sum(r['matching_batches'] for r in batch_rows),reserved_training_updates=0,
        primary_sources_sha256=digest(ROOT/'selection.json'),clean_data_sha256=digest(DATA/'data_manifest.json'),
        stress_gate_sha256=digest(ROOT/'person_audit/person_gate.json'))
    write_json(OUTPUT/'four_person_transfer_integrity.json',result);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    ready=[TRANSFER/f'seed_{seed}/complete.json' for seed in SEEDS]
    if args.wait:
        while any(not f.is_file() for f in ready):time.sleep(40)
    if any(not f.is_file() for f in ready):raise SystemExit(3)
    verify()
