"""Read the independent full-code qualification panel only after the original 256-item gate is sealed."""
import argparse
import numpy as np
from qwen_common import *
from qwen_course import entity_score


EXTRA_DATA=ROOT/'data_qwen_balanced_people_all16_qualification'
RECEIPT=ROOT/'receipts/clean_rare16_qualification_verified.json'


def measure(seed,split='course_reserve1',model=None,old_transfer=False):
    if old_transfer:
        cp,_=qualified(seed);outcome=cp.parent/'result.json'
        run=OUT/'balanced_transfer'/f'seed_{seed}'
    else:
        run=OUT/f'course_clean_{seed}';outcome=run/'result.json';cp=run/'adapter.pt'
    if not outcome.exists() or not jread(outcome)['gate'] or not cp.is_file():
        raise ValueError('Lock the original independent 256-item starting gate and checkpoint before this check')
    run.mkdir(parents=True,exist_ok=True);name=run/'full_code_start_check'
    if name.with_suffix('.json').is_file():return
    if not RECEIPT.is_file():raise ValueError('Independent 512-case full-code source is not verified')
    receipt=jread(RECEIPT)
    if not receipt['verified'] or receipt['data_manifest_sha256']!=digest(EXTRA_DATA/'data_manifest.json'):
        raise ValueError('Independent 512-case manifest differs from its source receipt')
    formal=active_root();classes=candidates(panel('train'));use_data(EXTRA_DATA)
    try:original=panel(split);edited=panel(split,'key_edit')
    finally:use_data(formal)
    if len(original['row_id'])!=512 or not np.all(original['frequency']==1):raise ValueError('Expected 512 independently reserved rare queries')
    if model is None:model=LookupModel.from_checkpoint(cp)
    ix=np.arange(len(original['row_id']))
    output={k:original[k] for k in ('row_id','family_id','global_labels','world_id','closure_id','query_actor','choices')}
    for label,p in [('orig',original),('key',edited)]:
        output[label+'_gold']=p['answer_ids']
        output.update({label+'_'+k:v for k,v in entity_score(model,p,ix,classes).items()})
    by=[]
    for fam in range(4):
        sel=original['family_id']==fam
        if set(original['global_labels'][sel].tolist())!=set(range(16)):raise ValueError('Incomplete code coverage in a family')
        for codeid in range(16):
            mask=sel&(original['global_labels']==codeid)
            group=dict(family=fam,global_code=codeid,n=int(mask.sum()))
            for key in ('pred4','pred16','pred_vocab'):
                orig=output['orig_'+key]==output['orig_gold'];edit=output['key_'+key]==output['key_gold']
                group.update({key+'_original':int(orig[mask].sum()),key+'_key':int(edit[mask].sum()),key+'_both':int((orig&edit&mask).sum())})
            by.append(group)
    compressed(name.with_suffix('.npz'),**output)
    panel_npz=EXTRA_DATA/(split+'.npz');key_npz=EXTRA_DATA/(split+'_key_edit.npz')
    raw=output['orig_pred4']==output['orig_gold'];flip=output['key_pred4']==output['key_gold']
    immutable_json(name.with_suffix('.json'),dict(seed=seed,scope='supplementary starting check only after the common reader was irreversibly selected on the separate 256 cases; never changes qualification',
        seed_checkpoint_sha=digest(cp),original_qualification_sha=digest(outcome),source='frozen original three-person reader' if old_transfer else 'independent four-person reader',split=split,
        qualified_panel=str(EXTRA_DATA),independent_receipt_sha=digest(RECEIPT),orig_sha=digest(panel_npz),key_sha=digest(key_npz),raw_scores_sha=digest(name.with_suffix('.npz')),
        total=512,closure_count=len(np.unique(original['closure_id'])),all_four_by_sixteen_cells=by,
        orig_correct=int(raw.sum()),edit_correct=int(flip.sum()),both_correct=int((raw&flip).sum()),rate=float(np.mean(raw&flip))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=SEEDS);p.add_argument('--split',default='course_reserve1');p.add_argument('--old-transfer',action='store_true');a=p.parse_args()
    init(a.seed);measure(a.seed,a.split,old_transfer=a.old_transfer)
