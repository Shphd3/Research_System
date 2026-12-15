"""A paired binding task where rule frequency varies and answer frequency is fixed."""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from train import LM, optimizer_for, rate_at, write_json

ARMS = ('dense_narrow','dense_wide','pre_e4','post_e4','pre_e4_fast_common','pre_random_e4')
SEEDS = (53,71,89)
BATCH, WARM, HIDDEN, INTERVAL = 32,128,640,64
VALUES = 16
A, B, QA, QB = 16,17,18,19
RULES = 12
RULE_OFFSET = 20
VOCAB = 32


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(seed,panel):
    rng = np.random.default_rng(seed)
    # 0 selects key A and 1 selects key B, balanced within each frequency group.
    target_slot = np.concatenate((rng.permutation([0,0,1,1]),rng.permutation([0]*4+[1]*4)))
    packets = np.repeat(np.arange(RULES),[18]*4+[1]*8)
    rule = np.concatenate([rng.permutation(packets) for _ in range(HIDDEN*BATCH//len(packets))])
    assert len(rule)==HIDDEN*BATCH
    warm_slot = np.concatenate([rng.permutation(np.repeat([0,1],BATCH//2)) for _ in range(WARM)])
    slot = np.concatenate((warm_slot,target_slot[rule]))
    query = np.concatenate((QA+warm_slot,RULE_OFFSET+rule))
    answer = np.empty(len(query),np.int64)
    for q in np.unique(query):
        mask = query==q
        n=mask.sum(); assert n%VALUES==0
        answer[mask]=np.concatenate([rng.permutation(VALUES) for _ in range(n//VALUES)])
        assert len(set(np.bincount(answer[mask],minlength=VALUES)))==1
    # Disjoint train/eval bound-value pairs. Every queried rule has exactly uniform answers.
    original = panel=='initial'
    train_offsets = np.array(list(range(1,12)) if original else [1,2,3,4,5,8,11,12,13,14,15])
    test_offsets = list(range(12,16)) if original else [6,7,9,10]
    offset = rng.choice(train_offsets,size=len(query))
    va=np.where(slot==0,answer,(answer-offset)%VALUES)
    vb=np.where(slot==1,answer,(answer+offset)%VALUES)
    reverse=rng.integers(2,size=len(query)).astype(bool)
    if panel=='fixed_slots':
        reverse[:]=False
    xx=np.column_stack((np.where(reverse,B,A),np.where(reverse,vb,va),np.where(reverse,A,B),np.where(reverse,va,vb),query))

    examples=[]; lookup={}
    for q in range(RULES):
        for a in range(VALUES):
            for delta in test_offsets:
                b=(a+delta)%VALUES
                for rev in ((0,) if panel=='fixed_slots' else (0,1)):
                    lookup[q,a,b,rev]=len(examples)
                    examples.append((q,a,b,rev))
    tested=[]; targets=[]; change=[]; opposite=[]; metrics_group=[]
    for q,a,b,rev in examples:
        tested.append([B,b,A,a,RULE_OFFSET+q] if rev else [A,a,B,b,RULE_OFFSET+q])
        targets.append((a,b)[target_slot[q]])
        # Hold the unqueried binding fixed and move the queried one to a second heldout combination.
        delta=test_offsets[(test_offsets.index((b-a)%VALUES)+1)%len(test_offsets)]
        a2,b2=((b-delta)%VALUES,b) if target_slot[q]==0 else (a,(a+delta)%VALUES)
        change.append(lookup[q,a2,b2,rev])
        peers=(np.arange(RULES)<4)==(q<4)
        same=np.flatnonzero(peers & (target_slot==target_slot[q]))
        other=np.flatnonzero(peers & (target_slot!=target_slot[q]))
        opposite_q=other[np.flatnonzero(same==q)[0]]
        opposite.append(lookup[opposite_q,a,b,rev]); metrics_group.append(0 if q<4 else 1)
    test_x=np.asarray(tested); test_y=np.asarray(targets); change=np.asarray(change); opposite=np.asarray(opposite)
    assert np.all(np.sum(test_x!=test_x[change],axis=1)==1) and np.all(test_y!=test_y[change])
    assert np.all(test_x[:,:4]==test_x[opposite,:4]) and np.all(test_y!=test_y[opposite])
    observed={(int(a),int(b)) for a,b in zip(va,vb)}
    assert not observed.intersection((a,b) for _,a,b,_ in examples)
    arrays=[np.ascontiguousarray(x) for x in (xx,answer,test_x,test_y,change,opposite,metrics_group)]
    meta=dict(seed=seed,panel=panel,train_offsets=train_offsets.tolist(),test_offsets=test_offsets,head_rule_counts=np.bincount(rule,minlength=RULES)[:4].tolist(),
              tail_rule_counts=np.bincount(rule,minlength=RULES)[4:].tolist(),rule_selects=target_slot.tolist(),
              answers_each_head_rule=np.bincount(answer[query==RULE_OFFSET],minlength=VALUES).tolist(),
              answers_each_tail_rule=np.bincount(answer[query==RULE_OFFSET+4],minlength=VALUES).tolist(),
              train_sha256=hashlib.sha256(arrays[0].tobytes()+arrays[1].tobytes()).hexdigest(),
              test_sha256=hashlib.sha256(arrays[2].tobytes()+arrays[3].tobytes()).hexdigest(),
              eval_rows=len(examples),overlapping_bound_value_pairs=0)
    return [torch.from_numpy(a) for a in arrays],meta


@torch.no_grad()
def evaluate(model,data):
    _,_,x,y,changed,other,group=data
    model.eval(); loss=[]; pred=[]
    for i in range(0,len(x),128):
        logits=model(x[i:i+128])[:,-1,:]
        loss.append(F.cross_entropy(logits,y[i:i+128],reduction='none'))
        pred.append(logits.argmax(-1))
    loss=torch.cat(loss); pred=torch.cat(pred); correct=pred.eq(y)
    out={}
    for g,label in enumerate(('head','tail')):
        select=group==g
        out[label]=dict(questions=int(select.sum()),accuracy=float(correct[select].float().mean()),
                        pair_both=float((correct&correct[changed])[select].float().mean()),
                        opposite_queries_both=float((correct&correct[other])[select].float().mean()),
                        nll=float(loss[select].double().mean()))
    return out


def forward_macs(args):
    d=args.wide_width if args.arm=='dense_wide' else args.width
    t=args.seq
    # Actual PyTorch head projects every prefix position, including four without labels.
    total=t*VOCAB*d; dual=args.arm not in ('dense_narrow','dense_wide')
    for layer in range(args.layers):
        total += t*12*d*d+t*(t+1)*d
        if dual and layer>=args.layers//2:
            total += t*(d*d+4*d+16*d)+t*(t+1)*d
    return int(total)


def run_one(arm,seed,folder,panel):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    args=SimpleNamespace(arm=arm,seed=seed,width=32,wide_width=48,head_dim=8,layers=4,seq=5,
                         vocab=VOCAB,lr=.002,steps=WARM+HIDDEN,device='cpu')
    source=Path(__file__)
    hashes={'knowledge.py':file_hash(source),'train.py':file_hash(source.with_name('train.py'))}
    dest=folder/f'{arm}_{seed}.json'
    if dest.exists():
        saved=json.loads(dest.read_text())
        if saved['source_sha256']!=hashes or saved['args']!=vars(args):
            raise RuntimeError('Existing run differs from requested code or configuration')
        return dest.name
    data,manifest=records(seed,panel);xx,yy=data[:2]
    model=LM(args); opt=optimizer_for(model,args)
    eval_seconds=0.;train_seconds=0.; wall0=time.perf_counter();trajectory=[]
    def score(step):
        nonlocal eval_seconds
        start=time.perf_counter();scores=evaluate(model,data);eval_seconds+=time.perf_counter()-start
        exp=xx[WARM*BATCH:step*BATCH,-1] - RULE_OFFSET if step>WARM else torch.empty(0,dtype=torch.long)
        trajectory.append(dict(step=step,supervised_answers=step*BATCH,prefix_positions=step*BATCH*args.seq,
                               tokens_including_answers=step*BATCH*(args.seq+1),hidden_tail_exposures=int((exp>=4).sum()),
                               metrics=scores,train_seconds=train_seconds))
    score(0)
    for step in range(1,args.steps+1):
        start=time.perf_counter(); model.train();opt.zero_grad(set_to_none=True)
        lr=rate_at(args,step)
        for group in opt.param_groups:
            group['lr']=lr*(2 if group['common_fast'] and step<=args.steps//2 else 1)
        first=(step-1)*BATCH
        logits=model(xx[first:first+BATCH])[:,-1]
        loss=F.cross_entropy(logits,yy[first:first+BATCH]);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();train_seconds+=time.perf_counter()-start
        if step%INTERVAL==0:
            score(step)
    macs=forward_macs(args)
    result=dict(args=vars(args),source_sha256=hashes,manifest=manifest,trajectory=trajectory,
                train_seconds=train_seconds,eval_seconds=eval_seconds,worker_wall_seconds=time.perf_counter()-wall0,
                terminal_train_loss=float(loss.detach()),parameters=sum(p.numel() for p in model.parameters()),
                forward_macs_per_example=macs,forward_macs_to_budget=macs*BATCH*args.steps,
                forward_macs_definition='Full-vocab projection on all five positions, Q/K/V/O, FFN, gate and one selected low-rank expert per modified position; triangular QK and AV. Excludes softmax, norms, embeddings, AdamW and dispatch. Multiply by ~6 for approximate forward+backward matrix FLOPs.',
                metric_definition='pair_both requires correct original + targeted-binding counterfactual. opposite_queries_both requires correct reading of both opposite rules on the same unchanged prefix. Each is an average over enumerated original questions.',
                timing='Single PyTorch CPU thread per worker, 2 workers; train_seconds includes forward, backward, clipping, and optimizer, excludes periodic heldout scoring. Inputs prepared before clock.')
    write_json(dest,result)
    return dest.name


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panels',nargs='+',choices=['initial','symmetric_order','fixed_slots'],default=['initial'])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for panel in a.panels:
        dest=a.out if panel=='initial' else a.out/panel
        dest.mkdir(exist_ok=True)
        for seed in (SEEDS if panel=='initial' else (101,103,107)):
            jobs.extend((arm,seed,dest,panel) for arm in ARMS)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_one,*job) for job in jobs]
        for future in as_completed(futures):
            print(future.result(),flush=True)


if __name__=='__main__':
    main()
