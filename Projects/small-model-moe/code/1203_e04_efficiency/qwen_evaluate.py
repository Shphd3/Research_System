"""Independent confirmation for every registered E04 checkpoint after selection is sealed."""
from collections import defaultdict
import itertools
from pathlib import Path
import numpy as np
import torch
from qwen_common import *
from qwen_measure import bank,put_state,cache_inputs,outputs,wiki_measure,project_choices
from qwen_auto import formal_panel
from qwen_budget import prepare as prepare_budget,confirm_budget

ALLVAR=('orig','key_edit','irrel_edit','matched_ctrl_orig','matched_ctrl_edit')


@torch.inference_mode()
def confirm(seed):
    seal=OUT/'selection.json'
    if not seal.exists():raise RuntimeError('Wait for the three-seed model-selection seal')
    fold=OUT/f'fit_{seed}';out=OUT/f'confirm_{seed}';out.mkdir(exist_ok=True)
    prepare_budget(seed)
    if (out/'result.json').exists():
        confirm_budget(seed);return
    primary=out/'primary_confirmation.json'
    if primary.exists():
        confirm_budget(seed)
        dump(out/'result.json',dict(**jread(primary),budget_audit_sha=digest(OUT/f'budget_{seed}'/'result.json')))
        return
    ss=jread(seal);selected=ss['seeds'][str(seed)]
    cp,_=qualified(seed);model=LookupModel.from_checkpoint(cp)
    mats={};biases={};stats=torch.load(fold/'normalizer.pt',map_location='cuda',weights_only=False)
    for step in STEPS:
        ck=fold/f'step_{step:03}'/'adapters.pt'
        if digest(ck)!=selected['checkpoints'][str(step)]:raise ValueError('Changed sealed checkpoint')
        state=torch.load(ck,map_location='cuda',weights_only=False);e=bank(seed);put_state(e,state);mats[step]=e;biases[step]=state['bias'];(out/f'step_{step:03}').mkdir(exist_ok=True)
    classes=candidates(panel('train'));m0=next(iter(mats))
    for variant,d in itertools.product(ALLVAR,(0,128,256)):
        allsteps=STEPS if variant in ('orig','key_edit','matched_ctrl_orig','matched_ctrl_edit') and d==0 else (600,)
        pending=[s for s in allsteps if not (out/f'step_{s:03}'/f'test_d{d}_{variant}.npz').exists()]
        if not pending:continue
        pp=formal_panel(model,seed,'test',variant,d)
        # Full end-of-budget panel; at intermediate points all four frequency strata for
        # orig/key and all four strata on exactly-distance-matched unrelated edits too.
        idx=np.arange(len(pp['lengths']));storage={s:defaultdict(list) for s in pending};batch=24
        for off in range(0,len(idx),batch):
            r=take(pp,idx[off:off+batch]);c,b=cache_inputs(model,r);lab=tensor(r['family_id'])[:,None]
            perm=tensor(np.random.default_rng(206700+seed+off).permutation(len(lab)))
            prior=dense_outputs(c.native[:,0],model,r,classes)
            for s in pending:
                record=storage[s];hs,rr,pol=outputs(model,c,b,mats[s],stats,biases[s],lab,perm)
                scored=project_choices(model,{a:h for a,h in hs.items() if a!='course'},r,classes)
                for a,scor in {'course':prior,**scored}.items():
                    for k,v in scor.items():record[a+'__'+k].append(v)
                    record[a+'__route'].append(cpu(rr[a][:,0]).astype(np.int8) if a not in ('shared','course') else np.full(len(lab),-1,np.int8))
                record['gate__probs'].append(cpu(pol['gate'][1][:,0]))
            if off and off%(batch*64)==0:print('confirm',seed,variant,d,off,len(idx),'models',len(pending),flush=True)
        for s in pending:
            arr={k:np.concatenate(v) for k,v in storage[s].items()}
            for k in ('row_id','frequency','family_id','combo_id','shell_id','labels','answer_ids','u_ids','lengths','choices','evidence_pos','global_labels','path_answer_ids','world_id','closure_id','query_actor','raw_lengths','selector_input_tokens','bridge_input_tokens','predicted_files','generated_u'):
                if k in pp:arr[k]=pp[k]
            compressed(out/f'step_{s:03}'/f'test_d{d}_{variant}.npz',**arr)
        print('confirm saved',seed,d,variant,len(pending),flush=True)
    for step in STEPS:
        path=out/f'step_{step:03}'/'wiki_test.npz'
        if not path.exists():
            compressed(path,**wiki_measure(model,mats[step],stats,biases[step],seed,'test',True,step==600))
            print('wiki confirmed',seed,step,13824,flush=True)
    dump(primary,dict(seed=seed,selection_sha=digest(seal),all_checkpoints=list(STEPS),rows_per_panel=4096,
        exact_paired_views_0='all ten checkpoints: orig/key/matched_ctrl_orig/matched_ctrl_edit',final_all_views=15,wiki_targets=13824))
    confirm_budget(seed)
    dump(out/'result.json',dict(**jread(primary),budget_audit_sha=digest(OUT/f'budget_{seed}'/'result.json')))
