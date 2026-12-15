"""Replay the independent, all-code four-person baseline in four-, sixteen- and full-vocabulary space."""
import argparse
import time
import numpy as np
from data_balanced_results_replay import limits
from data_control_sources import RUN,OUTPUT,read_json,write_rows,write_json
from data_generate import digest
from data_panel import load_panel

DATA=RUN/'data_qwen_balanced_people_all16_qualification'
BASE=RUN/'results/qwen'
SELECTED=BASE/'balanced_transfer'
SEEDS=(17,29,43)


def replay():
    mandatory=read_json(BASE/'qualified_courses.json');index=read_json(BASE/'person_audit/person_gate.json')
    assert not index['requires_clean_replication']
    original=load_panel('course_reserve1',root=DATA);key=load_panel('course_reserve1','key_edit',root=DATA)
    code=np.asarray(read_json(DATA/'vocab.json')['codebook_ids']);lookup=np.full(151936,-1,int);lookup[code]=np.arange(16)
    stat=[];cells=[];worlds=[]
    for seed in SEEDS:
        prefix=SELECTED/f'seed_{seed}/full_code_start_check';zpath=prefix.with_suffix('.npz');ref=read_json(prefix.with_suffix('.json'))
        assert ref['source']=='frozen original three-person reader' and ref['raw_scores_sha']==digest(zpath)
        assert ref['orig_sha']==digest(DATA/'course_reserve1.npz') and ref['key_sha']==digest(DATA/'course_reserve1_key_edit.npz')
        with np.load(zpath) as z:
            for k in ('row_id','family_id','world_id','closure_id','query_actor','choices'):assert np.array_equal(z[k],original[k])
            ar=np.arange(512);opt=original['choices'];family=original['family_id'];closure=original['closure_id']
            vals={}
            for v,p in [('orig',original),('key',key)]:
                assert np.array_equal(z[v+'_gold'],p['answer_ids'])
                scores=z[v+'_scores16'];select=np.take_along_axis(scores,lookup[opt],axis=1)
                assert np.array_equal(z[v+'_pred4'],opt[ar,select.argmax(1)]) and np.array_equal(z[v+'_pred16'],code[scores.argmax(1)])
                full=z[v+'_pred_vocab'];m=lookup[full]>=0
                assert np.array_equal(scores[m,lookup[full[m]]],scores[m].max(1))
                for c in ('pred4','pred16','pred_vocab'):vals[v,c]=z[v+'_'+c]==p['answer_ids']
            assert len(set(closure.tolist()))==32 and all(np.sum(closure==j)==16 for j in set(closure.tolist()))
            expected={(r['family'],r['global_code']):r for r in ref['all_four_by_sixteen_cells']}
            for f in range(4):
                for label in range(16):
                    ix=(family==f)&(original['global_labels']==label);assert ix.sum()==8
                    d=dict(seed=seed,family=f,global_code=label,rows=8)
                    for c in ('pred4','pred16','pred_vocab'):
                        o=vals['orig',c];k=vals['key',c]
                        fields={c+'_original':int(o[ix].sum()),c+'_key':int(k[ix].sum()),c+'_both':int((o[ix]&k[ix]).sum())}
                        assert all(expected[f,label][j]==v for j,v in fields.items());d.update(fields)
                    cells.append(d)
            for c in ('pred4','pred16','pred_vocab'):
                o=vals['orig',c];k=vals['key',c];both=o&k
                stat.append(dict(seed=seed,scope=c,orig=int(o.sum()),key=int(k.sum()),both=int(both.sum()),n=512))
                for f in range(4):
                    for cid in np.unique(closure[family==f]):
                        ii=closure==cid
                        worlds.append(dict(seed=seed,scope=c,family=f,closure_id=int(cid),both=int(both[ii].sum()),n=int(ii.sum())))
            assert stat[-3]['both']==ref['both_correct']
    write_rows(OUTPUT/'full16_frozen_start_by_code.csv',cells);write_rows(OUTPUT/'full16_frozen_start_per_seed.csv',stat)
    summary=[]
    for scope in ('pred4','pred16','pred_vocab'):
        x=np.array([[[v['both']/v['n'] for v in worlds if v['seed']==s and v['scope']==scope and v['family']==f] for f in range(4)] for s in SEEDS])
        assert x.shape==(3,4,8)
        l,h=limits(x);summary.append(dict(scope=scope,pooled_three_seed_mean=float(x.mean()),paired_closure_low95=float(l),paired_closure_high95=float(h)))
    result=dict(source='old shared readers locked before independent 512-question four-person qualification; no checkpoint selection or extra training',
        verified_source_manifest=digest(DATA/'data_manifest.json'),parents_gate=digest(BASE/'qualified_courses.json'),subjects=512,independent_worlds=32,
        arm_seed_scores=stat,all16_per_family_counts_verified=len(cells),summary=summary)
    write_json(OUTPUT/'full16_old_start_certificate.json',result);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    pending=[SELECTED/f'seed_{s}/full_code_start_check.json' for s in SEEDS]
    if args.wait:
        while any(not x.is_file() for x in pending):time.sleep(30)
    if any(not x.is_file() for x in pending):raise SystemExit(3)
    replay()
