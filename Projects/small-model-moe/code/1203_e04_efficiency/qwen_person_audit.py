"""Freeze the six E04 readers and test changing the queried person or irrelevant name frequencies."""
import argparse
from collections import defaultdict
import itertools
from pathlib import Path
import numpy as np
import torch
from qwen_common import *
from qwen_measure import bank,put_state,outputs,project_choices


PANEL=ROOT/'data_qwen_person_audit'
OUTPUT=OUT/'person_audit'
MARKS=(0,80,600)
ARMS_ALL=('course',*ARMS)


def interface():
    import data_person_panel as data
    return data


def sources():
    api=interface()
    return tuple(api.VARIANTS)


def read(split,v,d):
    api=interface();p=api.load_panel(split,v,d,root=PANEL)
    import inspect
    args=inspect.signature(api.load_sidecar).parameters
    kwargs=({'root':PANEL} if 'root' in args else {})|({'distance':d} if 'distance' in args else {})
    return {**p,**api.load_sidecar(split,v,**kwargs)}


def freeze():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    seal=OUT/'selection.json'
    if not seal.is_file():raise RuntimeError('Wait until all three final readers and all six arms have been sealed')
    rec=jread(seal);data_sha=digest(PANEL/'data_manifest.json')
    spec=dict(selection_sha=digest(seal),course_registry_sha=digest(OUT/'qualified_courses.json'),panel_manifest_sha=data_sha,
        seeds=list(SEEDS),checkpoints={str(s):{str(t):rec['seeds'][str(s)]['checkpoints'][str(t)] for t in MARKS} for s in SEEDS},
        variants=list(sources()),distances=[0,128,256],prespecified='no tuning on any person-audit split; paired changes to question owner or unrelated noise aliases; confirm independently',
        first_hop='extra direct intermediate query on the independent calibration set at distance zero; unrestricted full-vocabulary greedy and actual four in-document entities',
        negative_controls='current-batch validation/deployment permutation uses the same base seed across all intervention variants; all model outputs projected jointly in FP32')
    immutable_json(OUTPUT/'frozen.json',spec)
    immutable_json(OUTPUT/'risk_protocol.json',dict(scorer_sha=digest(Path(__file__)),estimand_sha=digest(Path(__file__).with_name('qwen_person_results.py')),
        frozen_sha=digest(OUTPUT/'frozen.json'),risk_gate='shared 600 d0 original minus query_edit or noise_wrong >=10pp paired interval lower >0; resample three seeds, four families and worlds within each of the four shells of each selected family'))
    return spec


def first_scores(model,hs,row):
    arm=list(hs);n=len(row['lengths'])
    h=torch.cat([hs[a][:,1].float() for a in arm],0)
    opt=tensor(np.concatenate([row['u_choices']]*len(arm)));gold=tensor(np.tile(row['u_ids'],len(arm)))
    scores=logits(model,h);z=scores.gather(1,opt);pred=z.argmax(1)
    take=torch.arange(len(h),device=h.device);probs=z.softmax(1)
    own=tensor(np.concatenate([row['actor_u_ids']]*len(arm)))
    out={k:cpu(v) for k,v in dict(u_pred4=opt[take,pred],u_pred_vocab=scores.argmax(1),
          u_p4_gold=(probs*(opt==gold[:,None])).sum(1),u_p_vocab_gold=(scores[take,gold]-scores.logsumexp(1)).exp(),
          u_p4_actor=(scores.gather(1,own)-z.logsumexp(1,keepdim=True)).exp()).items()}
    return {a:{k:v[i*n:(i+1)*n] for k,v in out.items()} for i,a in enumerate(arm)}


def actor_scores(scores,row,classes):
    vocab={int(k):i for i,k in enumerate(classes)}
    position=np.vectorize(vocab.__getitem__,otypes=[np.int32]);s=scores['scores16'].astype(np.float64)
    ix=np.arange(len(s));truth=s[ix,position(row['answer_ids'])]
    owners=s[ix[:,None],position(row['actor_answer_ids'])]
    opt=s[ix[:,None],position(row['choices'])];m=opt.max(1);lse=m+np.log(np.exp(opt-m[:,None]).sum(1))
    full=scores['p_vocab'].astype(np.float64)[:,None]*np.exp(owners-truth[:,None]);four=np.exp(owners-lse[:,None])
    return dict(actor_p4=four.astype(np.float32),actor_p_vocab=full.astype(np.float32),
                predicts_actor=(scores['pred4'][:,None]==row['actor_answer_ids']))


@torch.inference_mode()
def score(seed,split):
    spec=freeze();dst=OUTPUT/f'seed_{seed}'/split;dst.mkdir(parents=True,exist_ok=True)
    receipt=dst/'complete.json'
    if receipt.is_file():return
    if jread(OUT/'qualified_courses.json')['deployment']!='single_native_forward':raise ValueError('This audit is bound to the actual bare-code single-forward qualification')
    model=LookupModel.from_checkpoint(qualified(seed)[0]);fit=OUT/f'fit_{seed}'
    stats=torch.load(fit/'normalizer.pt',map_location='cuda',weights_only=False)
    models={};bias={}
    for step in MARKS:
        ck=fit/f'step_{step:03}'/'adapters.pt'
        if digest(ck)!=spec['checkpoints'][str(seed)][str(step)]:raise ValueError('Changed reader')
        st=torch.load(ck,map_location='cuda',weights_only=False);e=bank(seed);put_state(e,st);models[step]=e;bias[step]=st['bias']
        (dst/f'step_{step:03}').mkdir(exist_ok=True)
    classes=candidates(panel('train'))
    ordered=('orig','query_edit','noise_wrong')+tuple(v for v in sources() if v not in ('orig','query_edit','noise_wrong'))
    for dist,variant in itertools.product((0,128,256),ordered):
        files={s:dst/f'step_{s:03}'/f'{variant}_d{dist}.npz' for s in MARKS}
        todo=[s for s in MARKS if not files[s].is_file()]
        if not todo:continue
        p=read(split,variant,dist);n=len(p['lengths']);store={s:defaultdict(list) for s in todo}
        bridge=split=='calibration' and dist==0
        for off in range(0,n,24):
            r=take(p,np.arange(off,min(off+24,n)));x,pos=arrays(r,bridge=bridge);c=prepare_cache(model,x,pos);base=baseline(model,c)
            lab=tensor(r['family_id'])[:,None].expand(-1,pos.shape[1]);perm=tensor(np.random.default_rng(206700+seed+off).permutation(len(lab)))
            for s in todo:
                h,rt,pol=outputs(model,c,base,models[s],stats,bias[s],lab,perm)
                dec=project_choices(model,h,r,classes);u=first_scores(model,h,r) if bridge else {}
                for a,z in dec.items():
                    values={**z,**actor_scores(z,r,classes),**u.get(a,{}),'route':cpu(rt[a][:,0]).astype(np.int8) if a not in ('course','shared') else np.full(len(lab),-1,np.int8)}
                    if bridge:values['u_route']=cpu(rt[a][:,1]).astype(np.int8) if a not in ('course','shared') else np.full(len(lab),-1,np.int8)
                    for k,val in values.items():store[s][a+'__'+k].append(val)
                store[s]['gate__probs'].append(cpu(pol['gate'][1][:,0]))
        for s in todo:
            out={k:np.concatenate(y) for k,y in store[s].items()}
            # Preserve all small per-row truth, distance and person-frequency metadata supplied by the panel.
            out.update({k:v for k,v in p.items() if k!='input_ids' and isinstance(v,np.ndarray) and v.ndim and len(v)==n})
            compressed(files[s],**out)
        print('person',seed,split,variant,dist,n,flush=True)
    dump(receipt,dict(seed=seed,split=split,panel_manifest_sha=spec['panel_manifest_sha'],frozen_sha=digest(OUTPUT/'frozen.json'),
                      marks=MARKS,distances=[0,128,256],variants=sources()))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,choices=SEEDS,default=17)
    ap.add_argument('--stage',choices=('freeze','score','gate','aggregate'),default='score')
    ap.add_argument('--split',choices=('calibration','confirmation','both'),default='both')
    args=ap.parse_args()
    if args.stage=='freeze':freeze()
    elif args.stage in ('aggregate','gate'):
        from qwen_person_results import aggregate,gate
        (gate if args.stage=='gate' else aggregate)()
    else:
        init(args.seed)
        for sp in (('calibration','confirmation') if args.split=='both' else (args.split,)):score(args.seed,sp)
