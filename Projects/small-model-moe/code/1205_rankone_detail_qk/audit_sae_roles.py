"""Probe Q-residual SAE context dependence on balanced, controlled role questions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from audit_k_common import load_checkpoint
from audit_sae_features import LAYERS, observe, rows_csv
from model import _rope
from rankone import span_basis

ROLE = ("donor", "receiver", "teacher", "student")
NAMES = ("Alice","Bob","Claire","David","Emma","Frank","Grace","Henry","James","Kate",
         "Leo","Maya","Nina","Oscar","Paul","Rose","Sam","Tom","Vera","Will")
QUESTIONS = (
    ("Who gave the book to someone else?", "Who took the book from someone else?",
     "Who led the lesson for someone else?", "Who learned the lesson from someone else?"),
    ("Which person passed the book over?", "Which person got the book afterward?",
     "Which person provided the instruction here?", "Which person listened to the instruction?"),
    ("Whose hands did the book leave?", "Whose hands did the book reach?",
     "Whose guidance did the lesson use?", "Whose skills did the lesson develop?"),
    ("Name the person who handed off the book.", "Name the person who ended with the book.",
     "Name the person who delivered the lesson today.", "Name the person who attended the lesson today."),
)
CONTEXTS = (
    "The meeting included a book handoff and a lesson. Entries for {a}: {a0}, {a1}. Entries for {b}: {b0}, {b1}.",
    "There was a handoff of a book as well as a lesson. The log for {a}: {a0}, {a1}. The log for {b}: {b0}, {b1}.",
    "Two events took place, an exchange of a book and a lesson. File for {a}: {a0}, {a1}. File for {b}: {b0}, {b1}.",
    "The two people met for a book handoff and an instructional session. Roles for {a}: {a0}, {a1}. Roles for {b}: {b0}, {b1}.",
)
FILLER = (" Later the room was closed and the papers were stored. The chairs were moved to the hall "
          "before the next meeting. The notes describe the same two people.")
VARIANTS = ("orig","key_edit","irrel_edit")
READOUTS = ("hidden","q_residual","sae","energy","expert")
PROMPT_LENGTH = 96


def panel(tokenizer, n_stories):
    rng = np.random.default_rng(481)
    all_cases = []
    known = {role: tokenizer.encode(" "+role,add_special_tokens=False).ids[0] for role in ROLE}
    assert all(len(tokenizer.encode(" "+role,add_special_tokens=False).ids)==1 for role in ROLE)
    for split in (0,1):
        for n in range(n_stories):
            names = rng.choice(NAMES[split*10:split*10+10],size=2,replace=False).tolist()
            answer_ids = [tokenizer.encode(" "+name,add_special_tokens=False).ids for name in names]
            assert all(len(v)==1 for v in answer_ids)
            answer_ids = [v[0] for v in answer_ids]
            flip_slots = bool((n//4)%2)
            init = [n%2,(n//2)%2]
            scaffold = CONTEXTS[split*2 + (n//8)%2]
            for form in (split*2,split*2+1):
                for operation, prompt in enumerate(QUESTIONS[form]):
                    data = []
                    family = operation//2
                    for variant in VARIANTS:
                        assignment = init[:]
                        if variant!="orig":
                            changed = family if variant=="key_edit" else 1-family
                            assignment[changed] ^= 1
                        group_a = [ROLE[assignment[0]], ROLE[2+assignment[1]]]
                        group_b = [ROLE[1-assignment[0]], ROLE[3-assignment[1]]]
                        if flip_slots:
                            group_a = group_a[::-1]
                            group_b = group_b[::-1]
                        context = scaffold.format(a=names[0],b=names[1],a0=group_a[0],a1=group_a[1],
                                                  b0=group_b[0],b1=group_b[1])
                        excerpt = context+FILLER+"\n"+prompt+"\nAnswer:"
                        length = len(tokenizer.encode(excerpt,add_special_tokens=False).ids)
                        extra = PROMPT_LENGTH-length
                        assert extra >= 0
                        prefix = "Note. "*(extra//2)+("Note " if extra%2 else "")
                        text = prefix+excerpt
                        ids = tokenizer.encode(text,add_special_tokens=False).ids
                        # Fix the absolute query position across paraphrases and stories.
                        while len(ids)<PROMPT_LENGTH:
                            text = "Note "+text
                            ids = tokenizer.encode(text,add_special_tokens=False).ids
                        assert len(ids)==PROMPT_LENGTH,(len(ids),text)
                        assert ids[-1]==tokenizer.encode(":",add_special_tokens=False).ids[0]
                        assert all(ids.count(token)==1 for token in known.values())
                        original_answer = int(init[family]!=operation%2)
                        answer = int(assignment[family]!=operation%2)
                        pos_gold = ids.index(known[ROLE[operation]])
                        pos_foil = ids.index(known[ROLE[operation^1]])
                        data.append(dict(split="fit" if split==0 else "heldout",story=split*n_stories+n,
                            form=form,operation=operation,role=ROLE[operation],variant=variant,text=text,ids=ids,
                            answer=names[answer],gold_slot=answer,original_gold_slot=original_answer,
                            candidates=answer_ids,names=names,role_token=pos_gold,foil_token=pos_foil))
                    a,b,c=[v["ids"] for v in data]
                    key=[j for j in range(len(a)) if a[j]!=b[j]]
                    ctrl=[j for j in range(len(a)) if a[j]!=c[j]]
                    assert len(key)==len(ctrl)==2 and Counter(a)==Counter(b)==Counter(c)
                    assert max(abs(x-y) for x,y in zip(key,ctrl))<=2,(key,ctrl)
                    assert min(PROMPT_LENGTH-1-x for x in key+ctrl)>=40
                    assert all(a.index(t)==b.index(t)==c.index(t) for t in answer_ids)
                    assert data[0]["gold_slot"]!=data[1]["gold_slot"]
                    assert data[0]["gold_slot"]==data[2]["gold_slot"]
                    all_cases.extend([dict(v,key_positions=key,control_positions=ctrl) for v in data])
    return all_cases


def evidence_masses(site,x,qr,delta,gate,rotary,evidence,foil):
    qc, _ = site.q_proj.forward_split(x)
    kc, kr = site.k_proj.forward_split(x)
    if site.q_proj.rank:
        basis = span_basis(site.q_proj.u.detach()).to(delta.dtype)
        delta = delta-(delta @ basis) @ basis.T
    shared_q = site.position(qc+qr,site.q_norm,site.nq,*rotary)[:,:,-1:]
    detail_q = site.position(qr+delta,site.q_norm,site.nq,*rotary)[:,:,-1:]*gate[:,None,-1:,None].to(qr.dtype)
    root_q = site.position(qr,site.q_norm,site.nq,*rotary)[:,:,-1:]*gate[:,None,-1:,None].to(qr.dtype)
    shared_k = site.position(kc+kr,site.k_norm,site.nk,*rotary)
    detail_k = site.position(kr,site.k_norm,site.nk,*rotary)
    rows = []
    for q,k in ((shared_q,shared_k),(root_q,detail_k),(detail_q,detail_k)):
        with torch.autocast("cuda",enabled=False):
            logits = (q.float() @ k.float().repeat_interleave(site.nq//site.nk,1).transpose(-1,-2)) / site.d**.5
        mass = logits.squeeze(-2).softmax(-1).mean(1)
        rows.append(torch.stack((mass.gather(1,evidence[:,None])[:,0],mass.gather(1,foil[:,None])[:,0]),dim=1))
    return torch.stack(rows,dim=1).cpu().numpy()


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def interval(by_story, weights):
    point = by_story.mean(axis=0)
    bounds = np.quantile(weights@by_story / len(by_story),[.025,.975],axis=0)
    return dict(mean=point.tolist(),low=bounds[0].tolist(),high=bounds[1].tolist())


def summarize(cases,reps,margins,masses,gates,stories):
    operation = np.array([c["operation"] for c in cases])
    story = np.array([c["story"] for c in cases])
    actual = np.array([c["gold_slot"] for c in cases])
    original = np.array([c["original_gold_slot"] for c in cases])
    first = np.arange(0,len(cases),3)
    fit = first[story[first]<stories]
    held = first[story[first]>=stories]
    assert np.all(story[held].reshape(stories,8)==np.arange(stories,2*stories)[:,None])
    weights = np.random.default_rng(84).multinomial(stories,np.full(stories,1/stories),size=2000)
    flipped = held+1
    bad = held+2
    result = {}
    for layer in LAYERS:
        rep = reps[layer]
        scores = {}
        edit = {}
        for name in READOUTS:
            data = rep[name]
            if name == "expert":
                count = np.zeros((4,4),dtype=int)
                np.add.at(count,(data[fit],operation[fit]),1)
                prediction = count.argmax(-1)[data[held]]
                d_key = data[held]!=data[flipped]
                d_ctrl = data[held]!=data[bad]
            else:
                direction = normalized(data-data[fit].mean(0))
                proto = normalized(np.array([direction[fit][operation[fit]==g].mean(0) for g in range(4)]))
                prediction = (direction[held]@proto.T).argmax(-1)
                if name=="energy":
                    d_key = np.abs(data[held]-data[flipped]).sum(1)/2
                    d_ctrl = np.abs(data[held]-data[bad]).sum(1)/2
                else:
                    unit = normalized(data)
                    d_key = 1 - (unit[held]*unit[flipped]).sum(1)
                    d_ctrl = 1 - (unit[held]*unit[bad]).sum(1)
            correct = (prediction==operation[held]).reshape(stories,8)
            scores[name] = interval(correct.mean(1),weights)
            diff=d_key.astype(float)-d_ctrl.astype(float)
            edit[name] = dict(key=float(d_key.mean()),control=float(d_ctrl.mean()),
                              key_minus_control=interval(diff.reshape(stories,8).mean(1),weights))
        assert len(held) == stories * 8
        matrix=np.zeros((4,4),dtype=int)
        np.add.at(matrix,(operation[held],rep["expert"][held]),1)
        mass = masses[layer][held]
        delta = mass[:,:,0] - mass[:,:,1]
        result[layer] = dict(role_classification=scores, edit_sensitivity=edit, routing_matrix=matrix.tolist(),
            mean_gate=float(gates[layer][held].mean()),
            positive_minus_foil_attention=interval(delta.reshape(stories,8,3).mean(1),weights),
            leaf_minus_root_evidence_margin=interval((delta[:,2]-delta[:,1]).reshape(stories,8).mean(1),weights))
    correct = (margins>0)==(actual==0)
    orig_signed=margins*np.where(original==0,1.,-1.)
    change=np.abs(orig_signed[held]-orig_signed[flipped])-np.abs(orig_signed[held]-orig_signed[bad])
    answer = dict(accuracy={v:float(correct[held+i].mean()) for i,v in enumerate(VARIANTS)},
        flip_pair_both_right=float((correct[held]&correct[flipped]).mean()),
        absolute_logodds_key_minus_control=interval(change.reshape(stories,8).mean(1),weights))
    return result, answer


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    cases=panel(tokenizer,args.stories_per_split)
    model,cfg,_,digest=load_checkpoint(args.config,args.checkpoint,args.out)
    rows = []
    reps = {i:{name:[] for name in READOUTS} for i in LAYERS}
    masses = {i:[] for i in LAYERS}
    gates = {i:[] for i in LAYERS}
    margins = []
    with observe(model) as captured, torch.autocast("cuda",torch.bfloat16):
        for start in range(0,len(cases),24):
            batch=cases[start:start+24]
            ids=torch.tensor([v["ids"] for v in batch],device="cuda")
            evidence=torch.tensor([v["role_token"] for v in batch],device="cuda")
            foil=torch.tensor([v["foil_token"] for v in batch],device="cuda")
            rotary=_rope(PROMPT_LENGTH,model.options.head_dim,model.options.rope_theta,ids.device,torch.bfloat16)
            hidden=model.forward_features(ids)[1][:,-1]
            candidates=torch.tensor([v["candidates"] for v in batch],device="cuda")
            logit=(hidden[:,None].float()*model.output_weight[candidates].float()).sum(-1)
            margin=(logit[:,0]-logit[:,1]).cpu().numpy()
            margins.extend(margin)
            for layer in LAYERS:
                x, qr, delta, values, idx, scores, gate, route=captured[layer]
                z=values.new_zeros((len(batch),scores.size(2)*model.layers[layer].self_attn.q_side.features_per_group))
                z.scatter_(1,idx[:,-1],values[:,-1])
                score=scores[:,-1]
                fractions=score/score.sum(-1,keepdim=True).clamp_min(1e-12)
                record=(x[:,-1], qr[:,-1], z, fractions, route[:,-1])
                for name, value in zip(READOUTS,record):
                    reps[layer][name].append(value.cpu().numpy() if name=="expert" else value.float().cpu().numpy())
                heat=evidence_masses(model.layers[layer].self_attn,x,qr,delta,gate,rotary,evidence,foil)
                masses[layer].append(heat)
                gates[layer].append(gate[:,-1].float().cpu().numpy())
                top_values, top_features = values[:,-1,:5].float().cpu().numpy(), idx[:,-1,:5].cpu().numpy()
                for j,item in enumerate(batch):
                    relative=float(margin[j])*(1 if item["gold_slot"]==0 else -1)
                    rows.append(dict(story=item["story"],split=item["split"],form=item["form"],role=item["role"],
                        variant=item["variant"],layer=layer,expert=int(route[j,-1]),gate=float(gate[j,-1]),
                        features=" ".join(map(str,top_features[j])),values=" ".join(f"{v:.3f}" for v in top_values[j]),
                        group_energy_fraction=" ".join(f"{v:.4f}" for v in fractions[j].cpu().tolist()),
                        gold_foil_logodds=relative,correct=int(relative>0),answer=item["answer"],
                        shared_role_mass=float(heat[j,0,0]),shared_foil_mass=float(heat[j,0,1]),
                        root_role_mass=float(heat[j,1,0]),root_foil_mass=float(heat[j,1,1]),
                        detail_role_mass=float(heat[j,2,0]),detail_foil_mass=float(heat[j,2,1])))
    reps={layer:{k:np.concatenate(v) for k,v in entries.items()} for layer,entries in reps.items()}
    masses={layer:np.concatenate(blocks) for layer,blocks in masses.items()}
    gates={layer:np.concatenate(blocks) for layer,blocks in gates.items()}
    result,answer=summarize(cases,reps,np.asarray(margins),masses,gates,args.stories_per_split)
    rows_csv(args.out/"role_routes.csv",rows)
    with (args.out/"role_panel.jsonl").open("w") as f:
        for v in cases:
            f.write(json.dumps(v,ensure_ascii=False)+"\n")
    (args.out/"roles.json").write_text(json.dumps(dict(status="PASS",checkpoint_sha256=digest,
        prompts=len(cases),heldout_orig=len(cases)//6,position=PROMPT_LENGTH-1,chance=.25,
        attention_order=["shared","detail_without_leaf","detail_with_leaf"],
        decision=answer,layers=result),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","checkpoint","out","tokenizer"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--stories-per-split",type=int,default=24)
    cli=p.parse_args()
    run(cli)
