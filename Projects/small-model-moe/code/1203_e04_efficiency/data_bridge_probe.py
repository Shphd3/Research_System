"""CPU-only, label-free self-generated bridge prompts on a separate 32-dossier diagnostic."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from data_control_sources import RUN,write_json,write_rows
from data_generate import Codec,digest
from data_natural_join import NATURAL,SIGNPOST,SINGLE

CODE=Path(__file__).resolve().parent
sys.path.append(str(CODE.parent/'1202_twohop_sae_routing'))
sys.path.append(str(CODE.parent/'1201_spectral_training'))
from a_model import LookupModel
from split_model import MODEL,rms

CONDITIONS={'opaque':SINGLE,'signpost':SIGNPOST,'natural':NATURAL}
VIEWS=('orig','key_edit','hop1_edit','hop1_irrel','matched_ctrl_orig','matched_ctrl_edit')
MODES=('single','generated','unrelated','given_gold_u')


def visible_prompt(raw,codec):
    """The ordinary prompt builder receives raw visible text only. It never opens a record."""
    facts,question=raw.split('\n? ');qs=question.splitlines();q=qs[0]
    words=set(re.findall(r'\b[A-Za-z]+\b',q));c0,=words&{'vk','zf'};c1,=words&{'xj','qp'}
    facts_by_person=defaultdict(list);files={}
    for line in facts.splitlines():
        m=re.fullmatch(r'The (home|work) file sends (\w+) \(\w+\) to (\w+)\.',line)
        if m:
            _,actor,place=m.groups();facts_by_person[actor].append(place)
        m=re.fullmatch(r'The (home|work) file \( (\w+) \) sends (\w+) to (\w+)\.',line)
        if m:
            table,cue,actor,place=m.groups();facts_by_person[actor].append(place);files[cue]=table
        m=re.search(r'\b(red|blue) file \( (\w+) \)',line)
        if m:files[m[2]]=m[1]
    if len(qs)>2:
        guide=re.fullmatch(r'Use the (home|work) file first and the (red|blue) file second\.',qs[1]);assert guide
        files[c0],files[c1]=guide.groups()
    actor,=words&facts_by_person.keys()
    possibilities=set(facts_by_person[actor]);assert len(possibilities)==2
    unrelated=next(b for k,vals in facts_by_person.items() if k!=actor for b in vals if b not in possibilities)
    first=f'the {files[c0]} file ( {c0} )' if c0 in files else f'the file marked {c0}'
    second=f'the {files[c1]} file ( {c1} )' if c1 in files else f'the file marked {c1}'
    p1=f'\nFirst lookup. According to {first}, {actor} goes to'
    p2=f'.\nSecond lookup. According to {second}, the code for this entity is'
    return tuple(codec.ids(raw)),tuple(codec.ids(p1)),tuple(codec.ids(p2)),codec.one(' '+unrelated),p1,p2


@torch.inference_mode()
def features(model,inputs,positions):
    n=max(len(x) for x in inputs);arr=np.zeros((len(inputs),n),np.int64)
    for i,x in enumerate(inputs):arr[i,:len(x)]=x
    ids=torch.as_tensor(arr);pos=torch.as_tensor(np.asarray(positions,dtype=np.int64));x=model.embed(ids);rope=model.rope(ids)
    for block in model.layers:x=block.finish(x,block.attn(rms(x,block.pre),rope))
    return rms(x[torch.arange(len(x))[:,None],pos],model.norm).float()


def item_score(logits,vec,model,answer_idxs,gold):
    pool=logits[answer_idxs];j=int(pool.argmax());v=int(logits.argmax());idx=answer_idxs.index(gold)
    direct=(model.fp32_head[answer_idxs]*vec).sum(-1)
    return dict(pred4=answer_idxs[j],pred_vocab=v,p_gold4=float(pool.softmax(0)[idx]),p_gold_vocab=float((logits[gold]-logits.logsumexp(0)).exp()),
                chosen_probability4=float(pool.softmax(0).max()),direct_choice_argmax_diff=int(j!=int(direct.argmax())),
                direct_max_abs=float((pool-direct).abs().max()))


def run(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(120304);np.random.seed(120304);codec=Codec()
    out=RUN/'results'/'independent_controls'/'bridge_probe';out.mkdir(parents=True,exist_ok=True)
    model=LookupModel(seed=17,device='cpu').eval().requires_grad_(False)
    # No updates are executed, including the zero-initialized adapter. Use the native path in features.
    manifests={k:json.loads((dr/'diagnostic_manifest.json').read_text()) for k,dr in CONDITIONS.items()}
    selection=None;raw_records=[];inputs=[];time0=time.monotonic()
    for condition,root in CONDITIONS.items():
        assert digest(root/'diagnostic.jsonl')==manifests[condition]['files_sha256']['diagnostic.jsonl']
        ds=[json.loads(l) for l in (root/'diagnostic.jsonl').open()]
        ids=sorted(i for group in range(16) for i in [k for k,d in enumerate(ds) if d['combo_id']==group][:2]);assert len(ids)==32
        if selection is not None:assert ids==selection
        selection=ids;buffer=[]
        for i in ids:
            for v in VIEWS:
                d=ds[i];r=d['versions'][v];pre,b1,b2,ctrl,s1,s2=visible_prompt(r['text'],codec)
                buffer.append(dict(row=i,family=d['family_id'],frequency=d['frequency'],condition=condition,view=v,
                    gold=codec.one(' '+r['answer']),gold_u=codec.one(' '+r['u']),labels=[codec.one(' '+w) for w in d['choices']],
                    pre=pre,b1=b1,b2=b2,ctrl=ctrl,s1=s1,s2=s2,original_text=r['text']))
        with torch.inference_mode():
            for start in range(0,len(buffer),args.batch):
                rows=buffer[start:start+args.batch];first=[r['pre']+r['b1'] for r in rows]
                fh=features(model,first,[[len(r['pre'])-1,len(t)-1] for t,r in zip(first,rows)])
                scores=F.linear(fh,model.fp32_head);emitted=scores[:,1].argmax(-1).numpy();modes={k:[] for k in MODES[1:]}
                for j,r in enumerate(rows):
                    ids0={k:r.get(k) for k in ('row','family','frequency','condition','view','gold','gold_u')};ids0.update(first_generated_id=int(emitted[j]),first_generated_piece=codec.tok.decode([int(emitted[j])],skip_special_tokens=False),
                                 first_gold_vocab_prob=float((scores[j,1,r['gold_u']]-scores[j,1].logsumexp(0)).exp()),control_bridge_id=r['ctrl'])
                    val=item_score(scores[j,0],fh[j,0],model,r['labels'],r['gold']);raw_records.append({**ids0,'mode':'single',**val})
                    inputs.append(dict(**ids0,single_prefix_sha256=hashlib.sha256(r['original_text'].encode()).hexdigest(),first_suffix=r['s1'],second_suffix=r['s2'],
                                       generated_bridge_token=int(emitted[j]),unrelated_bridge_token=r['ctrl'],ordinary_bridge_tokens_from_full_vocab=True,
                                       first_stage=scores[j,1].argmax().item(),full_generated_text=codec.tok.decode(list(first[j])+[int(emitted[j])]+list(r['b2']),skip_special_tokens=False)))
                    r['ids0']=ids0
                    for mode,bridge in (('generated',int(emitted[j])),('unrelated',r['ctrl']),('given_gold_u',r['gold_u'])):
                        modes[mode].append(first[j]+(bridge,)+r['b2'])
                for mode,seq in modes.items():
                    h=features(model,seq,[[len(t)-1] for t in seq])[:,0];lg=F.linear(h,model.fp32_head)
                    for j,r in enumerate(rows):raw_records.append({**r['ids0'],'mode':mode,**item_score(lg[j],h[j],model,r['labels'],r['gold'])})
        print('completed native CPU',condition,len(buffer),round(time.monotonic()-time0,1),flush=True)
        write_rows(out/(condition+'_rows.csv'),[r for r in raw_records if r['condition']==condition])
    with (out/'prompt_witness.jsonl').open('w') as f:
        for item in inputs:f.write(json.dumps(item,ensure_ascii=False)+'\n')
    write_rows(out/'raw_scores.csv',raw_records)
    summary=[];lookup={(r['condition'],r['mode'],r['row'],r['view']):r for r in raw_records}
    for cond in CONDITIONS:
        for mode in MODES:
            for freq in (0,16,8,3,1):
                selected=[i for i in selection if not freq or lookup[cond,mode,i,'orig']['frequency']==freq];n=len(selected)
                for fam in (-1,0,1,2,3):
                    ii=[i for i in selected if fam<0 or lookup[cond,mode,i,'orig']['family']==fam];n=len(ii)
                    hit=lambda i,v,key:lookup[cond,mode,i,v][key]==lookup[cond,mode,i,v]['gold']
                    row=dict(condition=cond,mode=mode,frequency=freq,family=fam,n=n,
                        first_correct=sum(lookup[cond,mode,i,'orig']['first_generated_id']==lookup[cond,mode,i,'orig']['gold_u'] for i in ii),
                        orig_correct=sum(hit(i,'orig','pred4') for i in ii),orig_correct_unrestricted=sum(hit(i,'orig','pred_vocab') for i in ii))
                    for view,goldbase,label in [('key_edit','orig','key'),('hop1_edit','orig','hop1'),('hop1_irrel','orig','irrel1'),('matched_ctrl_edit','matched_ctrl_orig','irrel2')]:
                        row[label+'_both']=sum(hit(i,goldbase,'pred4') and hit(i,view,'pred4') for i in ii)
                        row[label+'_both_full_vocab']=sum(hit(i,goldbase,'pred_vocab') and hit(i,view,'pred_vocab') for i in ii)
                    row['both_hops_and_orig_correct']=sum(all(hit(i,k,'pred4') for k in ('orig','key_edit','hop1_edit')) for i in ii)
                    summary.append(row)
    write_rows(out/'paired_counts.csv',summary)
    write_json(out/'run.json',dict(rows=selection,n=32,actual_cpu=torch.get_num_threads(),model=str(MODEL),native_weights_sha256=digest(MODEL/'model.safetensors'),
         source_sha256=digest(Path(__file__)),zero_adapter_path='original pretrained weights loaded; forward explicitly bypasses all model adapters',
         precision='native BF16 matmuls, FP32 final full vocabulary and same-hidden-state four-candidate dot products',views=list(VIEWS),modes=list(MODES),
         vocab_first='unrestricted argmax, exact one sampled token fed unchanged; gold supplied only in the named given_gold_u diagnostic and scoring',
         selection='first two row IDs in each of 16 family x frequency cells in the independently frozen paired diagnostic',elapsed_seconds=time.monotonic()-time0,
         cpu_fp32_top1_disagreements=sum(r['direct_choice_argmax_diff'] for r in raw_records)))


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--threads',type=int,default=12);cli.add_argument('--batch',type=int,default=8);run(cli.parse_args())
