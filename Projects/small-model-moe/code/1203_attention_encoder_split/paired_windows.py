"""Re-score frozen E06 endpoints, compare paired holdout windows at fixed seeds."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from train import GROUPS, LM, Windows, autocast, write_json

LOCAL_CONTRASTS=(('pre_e4','post_e4'),('pre_e8','pre_e4'),('sharedkv_pre_e4','pre_e4'),('dense_wide','dense_narrow'),('pre_e4','dense_wide'),('pre_e4','dense_narrow'))
SHORT_EXTRA=(('pre_random_e4','pre_e4'),('pre_e4_fast_common','pre_e4'),('pre_e4_freq','pre_e4'),('post_e4','dual_noexpert'),('sharedkv_pre_e4','sharedkv_post_e4'),('pre_e2','pre_e4'),('sharedkv_dense','dense_narrow'),('sharedkv_pre_e4','sharedkv_dense'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def score(folder,expected_steps):
    r=json.loads((folder/'result.json').read_text()); args=SimpleNamespace(**r['args'])
    assert args.steps==expected_steps and r['tokens']==args.steps*args.batch*args.seq
    # Reuse the portable local view if a training worker's mount point differs.
    view=Path('/data/250010109/training_data_views/dclm_pair_v1')
    if not Path(args.train_bin).exists():
        args.train_bin=str(view/'train/global-shard_01_of_10'/Path(args.train_bin).name)
    if not Path(args.val_bin).exists():
        args.val_bin=str(view/'validation/validation.bin')
    data=Windows(args);assert data.identity==r['data']
    ck=folder/'final.pt'; model=LM(args); blob=torch.load(ck,map_location='cpu',weights_only=False)
    assert blob['step']==args.steps and blob['tokens']==r['tokens']
    model.load_state_dict(blob['model']);del blob
    device=torch.device('cuda');model.to(device).eval();bins=torch.as_tensor(data.bins,device=device)
    sums=[];counts=[];shuffled_sums=[]
    with autocast(device):
        for i in range(args.eval_batches):
            x,y=data.batch_at('val',i,device)
            logits=model(x);ce=F.cross_entropy(logits.flatten(0,1).float(),y.flatten(),reduction='none').reshape_as(y)
            # Reuse the same real logits, preserving the per-position prediction vocabulary and targets.
            # Score a target against the equally long prefix of a different evaluation window.
            shift=args.batch//2
            unrelated=F.cross_entropy(logits.flatten(0,1).float(),y.roll(shift,dims=0).flatten(),reduction='none').reshape_as(y).roll(-shift,dims=0)
            groups=bins[y]
            masks=[groups==g for g in range(4)]+[torch.ones_like(y,dtype=torch.bool)]
            sums.append(torch.stack([(ce*m).sum(-1,dtype=torch.float64) for m in masks],-1).cpu().numpy())
            shuffled_sums.append(torch.stack([(unrelated*m).sum(-1,dtype=torch.float64) for m in masks],-1).cpu().numpy())
            counts.append(torch.stack([m.sum(-1) for m in masks],-1).cpu().numpy());del logits,ce
    s=np.concatenate(sums);c=np.concatenate(counts); expected=r['validation'][-1]['metrics']
    residual=[]
    for i,g in enumerate((*GROUPS,'all')):
        assert int(c[:,i].sum())==expected[g]['count']
        residual.append(abs(s[:,i].sum()/c[:,i].sum()-expected[g]['nll']))
    # The short suite ran on full H100s. A small cross-device BF16 kernel discrepancy is logged.
    tolerance=1e-5 if expected_steps==2048 else 5e-4
    assert max(residual)<tolerance,(folder,max(residual),tolerance)
    return s,np.concatenate(shuffled_sums),c,data.val_starts,dict(sha256=sha(ck),model_params=r['parameters'],terminal_metric_max_abs_replay_diff=float(max(residual)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,choices=(512,2048),required=True)
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    seeds=[97,109] if args.steps==2048 else [17,29,43]
    contrasts=LOCAL_CONTRASTS if args.steps==2048 else LOCAL_CONTRASTS+SHORT_EXTRA
    arms=sorted({a for pair in contrasts for a in pair})
    required={(a,k) for a in arms for k in seeds};folders={}
    for p in args.runs.glob('**/result.json'):
        try:
            result=json.loads(p.read_text()); cfg=result['args']; key=(cfg['arm'],cfg['seed'])
            if key in required and cfg['steps']==args.steps and (p.parent/'final.pt').is_file():
                if key in folders and folders[key]!=p.parent:
                    raise RuntimeError(f'Duplicate qualifying checkpoint for {key}')
                folders[key]=p.parent
        except KeyError:
            continue
    if set(folders)!=required:
        raise RuntimeError(f'Missing inputs: {sorted(required-set(folders))}')
    lock=Path('/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/local_mig.lock')
    with lock.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        started=time.time();records={};shuffled={}; refcounts=None; refstarts=None; provenance={}
        for key in sorted(required):
            s,unrelated,c,starts,meta=score(folders[key],args.steps)
            if refcounts is None:
                refcounts,refstarts=c,starts
            else:
                assert np.array_equal(c,refcounts) and np.array_equal(starts,refstarts)
            records[key]=s;shuffled[key]=unrelated;provenance[f'{key[0]}_{key[1]}']=meta
        # A shared resample across model arms and training seeds preserves heldout pairing.
        # This estimates variation across heldout windows, conditional on these trained weights.
        n=len(refstarts);rng=np.random.default_rng(120397); boots=5000
        weights=np.array([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(boots)],dtype=np.float64)
        np.savez_compressed(args.out/'per_window.npz',counts=refcounts,starts=refstarts,
                            **{f'sum_{a}_{k}':v for (a,k),v in records.items()},
                            **{f'shuffled_sum_{a}_{k}':v for (a,k),v in shuffled.items()})
        rows=[]
        for treatment,reference in contrasts:
            delta=np.stack([records[treatment,k]-records[reference,k] for k in seeds]);
            for label,d in list(zip(map(str,seeds),delta))+[('fixed_seed_mean',delta.mean(0))]:
                for g,name in enumerate((*GROUPS,'all')):
                    idx=refcounts[:,g];point=d[:,g].sum()/idx.sum();rep=(weights@d[:,g])/(weights@idx)
                    lo,hi=np.quantile(rep,(.025,.975));rows.append(dict(treatment=treatment,reference=reference,seed=label,group=name,
                        target_count=int(idx.sum()),windows=n,nll_difference=float(point),window_ci_low=float(lo),window_ci_high=float(hi)))
        context_rows=[]
        # The half-batch permutation forms disjoint swaps. Bootstrap each swapped pair jointly.
        batchsize=16
        assert all(json.loads((folder/'config.json').read_text())['args']['batch']==batchsize for folder in folders.values())
        batches=np.arange(n).reshape(-1,batchsize)
        left=batches[:,:batchsize//2].reshape(-1); right=batches[:,batchsize//2:].reshape(-1)
        npairs=len(left)
        pair_weights=np.array([np.bincount(rng.integers(0,npairs,npairs),minlength=npairs) for _ in range(boots)],dtype=np.float64)
        for arm in arms:
            delta=np.stack([shuffled[arm,k]-records[arm,k] for k in seeds]);
            for label,d in list(zip(map(str,seeds),delta))+[('fixed_seed_mean',delta.mean(0))]:
                for g,name in enumerate((*GROUPS,'all')):
                    idx=refcounts[:,g]; rep=(pair_weights@(d[left,g]+d[right,g]))/(pair_weights@(idx[left]+idx[right]));lo,hi=np.quantile(rep,(.025,.975))
                    context_rows.append(dict(arm=arm,seed=label,group=name,count=int(idx.sum()),shuffled_minus_real=float(d[:,g].sum()/idx.sum()),
                                             conditional_swap_pair_ci_low=float(lo),conditional_swap_pair_ci_high=float(hi)))
        with (args.out/'context_shuffle.csv').open('w') as f:
            wr=csv.DictWriter(f,list(context_rows[0]));wr.writeheader();wr.writerows(context_rows)
        csvfile=args.out/'paired_window_differences.csv' 
        with csvfile.open('w') as f:
            writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
        write_json(args.out/'replay.json',dict(elapsed_seconds=time.time()-started,resample_seed=120397,draws=boots,model_seeds=seeds,
                  cv='Nonparametric paired window bootstrap, resample whole sequences; seed mean conditional on fixed trained models. No adjustment for multiple comparisons.',
                  sign='treatment minus reference nats/target, negative favors treatment',
                  context='Descriptive post-launch endpoint check. For each target in a batch of 16 windows, re-use logits from a different window at the same position, cyclic shift 8. Same trained logits, target marginal and prefix lengths. Positive means matched real contexts help compared with unrelated real contexts. Cluster resampling uses the disjoint pairs of swapped validation windows.',groups=(*GROUPS,'all'),
                  source_sha256=sha(Path(__file__)),training_source_sha256=sha(Path(__file__).with_name('train.py')),
                  provenance=provenance,paired_csv_sha256=sha(csvfile)))
        print(csvfile,flush=True)


if __name__=='__main__':main()
