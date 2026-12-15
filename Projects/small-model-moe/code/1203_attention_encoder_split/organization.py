"""Change expert membership of rare rules while exactly matching every training-step load."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

import knowledge as task
from train import LM, optimizer_for, rate_at, write_json


def assignment(seed, selector):
    rng=np.random.default_rng(seed+120303)
    # One different head occupies each expert. Randomize arbitrary expert indices.
    organized=np.empty(task.RULES,dtype=np.int64)
    organized[:4]=rng.permutation(4)
    opposite_expert=np.empty(4,dtype=np.int64)
    opposite_sides=[]
    for key in (0,1):
        heads=np.flatnonzero(selector[:4]==key)
        tails=rng.permutation(np.flatnonzero(selector[4:]==key)+4)
        for i,h in enumerate(heads):
            organized[tails[2*i:2*i+2]]=organized[h]
        opposite_sides.append(rng.permutation(organized[heads]))
    l,r=opposite_sides;opposite_expert[l]=r;opposite_expert[r]=l
    mismatched=organized.copy();mismatched[4:]=opposite_expert[organized[4:]]
    for e in range(4):
        assert len(np.unique(selector[organized==e]))==1
        assert len(np.unique(selector[mismatched==e]))==2
    return organized,mismatched


def schedule(x,y,organized,seed):
    rng=np.random.default_rng(seed+42091)
    warm=task.WARM*task.BATCH
    rx=x[warm:,-1].numpy()-task.RULE_OFFSET
    queues=[np.flatnonzero(rx==r).tolist() for r in range(task.RULES)]
    hidden=[]
    head_rules=[np.flatnonzero(organized[:4]==e)[0] for e in range(4)]
    tail_rules=[np.flatnonzero(organized[4:]==e)+4 for e in range(4)]
    for _ in range(task.HIDDEN//5):
        variants=rng.permutation([-1,0,1,0,1])
        for rank in variants:
            batch=[]
            for e in range(4):
                batch.extend(queues[head_rules[e]].pop() for _ in range(8 if rank<0 else 7))
                if rank>=0:
                    batch.append(queues[tail_rules[e][rank]].pop())
            hidden.extend(rng.permutation(batch).tolist())
    assert all(not q for q in queues) and np.array_equal(np.sort(hidden),np.arange(len(rx)))
    indices=np.concatenate((np.arange(warm),warm+np.asarray(hidden)))
    return x[indices],y[indices]


def hashed(ids, salt):
    h=torch.bitwise_xor(ids,salt)
    h=torch.bitwise_xor(h,h>>16)*2246822519
    return torch.remainder(torch.bitwise_xor(h,h>>13),4)


def install_routes(model,mapping):
    tables=[]
    for block in model.blocks:
        gate=block.experts
        if gate is None:
            continue
        assert gate.fixed_route and gate.e==4
        # Inject only a categorical route index into the existing fixed-route branch.
        # The embeddings and all Q/K/V/FFN inputs still use the original token IDs.
        candidates=torch.arange(256);out=hashed(candidates,gate.salt)
        representatives=torch.stack([candidates[out==e][0] for e in range(4)])
        ids=torch.arange(task.VOCAB);ids[task.RULE_OFFSET:]=representatives[torch.as_tensor(mapping)]
        table=hashed(ids,gate.salt);assert table[task.RULE_OFFSET:].tolist()==mapping.tolist()
        tables.append(table)
        def map_ids(module,inputs,lookup=ids):
            source,control,original,mute,probe=inputs
            return source,control,lookup[original],mute,probe
        gate.register_forward_pre_hook(map_ids)
    return tables


def run(condition,panel,seed,folder):
    torch.set_num_threads(1);torch.manual_seed(seed)
    data,meta=task.records(seed,panel);selector=np.asarray(meta['rule_selects'])
    organized,mismatch=assignment(seed,selector)
    data[0],data[1]=schedule(data[0],data[1],organized,seed);x,y=data[:2]
    mapping=organized if condition=='organized' else mismatch
    args=SimpleNamespace(arm='pre_random_e4',seed=seed,width=32,wide_width=48,head_dim=8,layers=4,
                         seq=5,vocab=task.VOCAB,lr=.002,steps=task.WARM+task.HIDDEN,device='cpu')
    model=LM(args);tables=install_routes(model,mapping);opt=optimizer_for(model,args)
    train_seconds=eval_seconds=0.;trajectory=[];loads=[];head_loads=[];tail_loads=[]
    def score(step):
        nonlocal eval_seconds
        t=time.perf_counter();stats=task.evaluate(model,data);eval_seconds+=time.perf_counter()-t
        q=x[task.WARM*task.BATCH:step*task.BATCH,-1] if step>task.WARM else torch.empty(0)
        trajectory.append(dict(step=step,supervised_answers=step*task.BATCH,metrics=stats,
                               tail_rule_exposures=int((q>=task.RULE_OFFSET+4).sum()),train_seconds=train_seconds))
    score(0)
    for step in range(1,args.steps+1):
        start=time.perf_counter();lr=rate_at(args,step);model.train();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=lr
        lo=(step-1)*task.BATCH;xx=x[lo:lo+task.BATCH];yy=y[lo:lo+task.BATCH]
        logits=model(xx)[:,-1];loss=F.cross_entropy(logits,yy);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        train_seconds+=time.perf_counter()-start
        # Audit outside the timed optimizer path. Every layer's *actual* selected counts are captured.
        count=[b.experts.last_count.tolist() for b in model.blocks if b.experts is not None]
        expected=[torch.bincount(t[xx].flatten(),minlength=4).tolist() for t in tables]
        assert count==expected;loads.append(count)
        if step>task.WARM:
            q=xx[:,-1]-task.RULE_OFFSET
            ids=np.array(mapping[q]);h=np.bincount(ids[q.numpy()<4],minlength=4);t=np.bincount(ids[q.numpy()>=4],minlength=4)
            assert np.all(h+t==8) and np.all(h==h[0]) and np.all(t==t[0]);head_loads.append(h);tail_loads.append(t)
        if step%task.INTERVAL==0:score(step)
    folder.mkdir(parents=True,exist_ok=True)
    name=f'{panel}_{condition}_{seed}';np.savez_compressed(folder/(name+'_routing.npz'),
         total_counts=np.array(loads),hidden_head_query_counts=np.array(head_loads),hidden_tail_query_counts=np.array(tail_loads))
    hashes={f.name:task.file_hash(f) for f in (Path(__file__),Path(task.__file__),Path(__file__).with_name('train.py'))}
    result={'panel':panel,'condition':condition,'seed':seed,'rule_to_expert':mapping.tolist(),'rule_to_key':selector.tolist(),
            'seed_train_multiset_sha_from_existing_suite':meta['train_sha256'],'test_sha256':meta['test_sha256'],
            'training_exact_stream_sha256':hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest(),
            'source_sha256':hashes,'actual_all_step_route_counts_sha256':hashlib.sha256(np.asarray(loads,dtype='<i8').tobytes()).hexdigest(),
            'actual_route_count_by_layer_expert':np.sum(loads,axis=0).tolist(),'hidden_head_query_counts':np.sum(head_loads,axis=0).tolist(),
            'hidden_tail_query_counts':np.sum(tail_loads,axis=0).tolist(),'model_params':sum(p.numel() for p in model.parameters()),
            'forward_macs_per_example':task.forward_macs(args),'trajectory':trajectory,'train_seconds':train_seconds,'eval_seconds':eval_seconds,
            'initial_task':'Same actual E06 4-layer LM. Oracle map over inputs discloses whether rules need the same key; no answer value/storage order disclosed.',
            'routing':'Both use the hash-route path with identical learned tensors and surrogate gradients; fixed lookup rewrites only the ID seen by hash at the final query token in hidden-rule examples.'}
    write_json(folder/(name+'.json'),result)
    return name


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    jobs=[(c,q,s,a.out) for q in ('symmetric_order','fixed_slots') for s in (101,103,107) for c in ('organized','mismatch')]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for job in as_completed([pool.submit(run,*j) for j in jobs]): print(job.result(),flush=True)
    checks=[]
    for q in ('symmetric_order','fixed_slots'):
        for s in (101,103,107):
            pair=[json.loads((a.out/f'{q}_{c}_{s}.json').read_text()) for c in ('organized','mismatch')]
            for key in ('actual_all_step_route_counts_sha256','training_exact_stream_sha256','test_sha256','model_params','forward_macs_per_example'):
                assert pair[0][key]==pair[1][key]
            with np.load(a.out/f'{q}_organized_{s}_routing.npz') as u,np.load(a.out/f'{q}_mismatch_{s}_routing.npz') as v:
                assert all(np.array_equal(u[k],v[k]) for k in u.files)
            checks.append(dict(panel=q,seed=s,stream=pair[0]['training_exact_stream_sha256'],actual_loads=pair[0]['actual_all_step_route_counts_sha256']))
    write_json(a.out/'pairing.json',dict(pairs=checks,checked_steps_per_pair=768,checked_modified_layers=2))


if __name__=='__main__':main()
