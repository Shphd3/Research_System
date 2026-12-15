"""Isolate cross-combination, one-step transfer under a shared attention update."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experts_train import Bank, FAMILIES, ROOT, dump, logits_at, model_for, open_panel, sha


def losses(model, bank, panel, rows, batch, device):
    routes = np.zeros(len(panel['labels']), int)
    blocks = []
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            ix = rows[start:start + batch]
            logits = logits_at(model, bank, panel, routes, ix, device)
            targets = torch.as_tensor(panel['labels'][ix], device=device, dtype=torch.long)
            blocks.append(F.cross_entropy(logits, targets, reduction='none').cpu().numpy())
    return np.concatenate(blocks)


def run(args):
    suffix=('_hint' if args.hint else '')+('_endpoint' if args.endpoint else '')+('_uniform' if args.uniform_mapping else '')
    root=args.out/f'shared{suffix}_s{args.seed}'
    source = root / 'latest.pt'
    state = torch.load(source, map_location=args.device, weights_only=False)
    if state['step'] != args.checkpoint_step:
        raise ValueError(f"Expected shared step {args.checkpoint_step}, found {state['step']}")
    config = state['config_key']
    checkpoint = config['base']
    args.base_checkpoint = None if checkpoint == 'C step zero' else Path(checkpoint)
    if (config['group'], config['seed'], config['hint']) != ('shared', args.seed, args.hint):
        raise ValueError('Expected paired shared checkpoint')
    rng = np.random.default_rng(35178 + args.seed)
    model = model_for(args)
    bank = Bank('shared', args.seed).to(args.device)
    bank.load_state_dict(state['bank'])
    train = open_panel(args.data,'train',args.hint,args.endpoint)
    valid = open_panel(args.data,'val',args.hint,args.endpoint)
    if args.uniform_mapping:
        for panel in (train,valid):panel['labels']=panel['choices'][panel['end']]
    rows = np.flatnonzero(valid['freq'] == 1)
    zero_route = np.zeros(len(train['labels']), int)
    before = losses(model, bank, valid, rows, args.eval_batch, args.device)

    def reset():
        bank.load_state_dict(state['bank'])
        opt = torch.optim.AdamW(bank.parameters(), lr=config['peak_lr'], weight_decay=0)
        opt.load_state_dict(copy.deepcopy(state['optimizer']))
        for pg in opt.param_groups:
            pg['lr'] = config['peak_lr']
        opt.zero_grad(set_to_none=True)
        return opt

    # Adam has moments at a trained anchor. A zero-gradient step estimates their
    # inherited contribution; identical for each of the four source combinations.
    opt = reset()
    for p in bank.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    zero = losses(model, bank, valid, rows, args.eval_batch, args.device)
    sources, draws, diff, batch_rows = [], [], [], []
    for combo in np.unique(train['combo'][train['freq'] == 16]):
        eligible = np.flatnonzero(train['combo'] == combo)
        selected = rng.choice(eligible, (args.repeats, args.batch), replace=False)
        for rep, batch in enumerate(selected):
            opt = reset()
            logits = logits_at(model, bank, train, zero_route, batch, args.device)
            targets = torch.as_tensor(train['labels'][batch], dtype=torch.long, device=args.device)
            F.cross_entropy(logits, targets).backward()
            torch.nn.utils.clip_grad_norm_(bank.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            after = losses(model, bank, valid, rows, args.eval_batch, args.device)
            sources.append(int(combo)); draws.append(rep); diff.append(after-before); batch_rows.append(batch)
    diff = np.stack(diff).astype(np.float64)
    sources = np.asarray(sources)
    families = valid['family'][rows]
    matrix = []
    effects = np.empty((4,args.repeats,4))
    for src_family in range(4):
        src = np.flatnonzero(FAMILIES[sources] == src_family)
        for target_family in range(4):
            pick = families == target_family
            changes = diff[src][:,pick]
            effects[src_family,:,target_family] = changes.mean(1)
            matrix.append(dict(source_combo=int(sources[src[0]]),source_family=src_family,
                               target_combo=int(np.unique(valid['combo'][rows][pick]).item()),
                               target_family=target_family,mean_delta_nll=float(changes.mean()),
                               target_examples=int(pick.sum()),source_batches=len(src),
                               adjusted_for_momentum=float((changes - (zero-before)[pick]).mean())))
    same = np.eye(4,dtype=bool)
    eff = effects.mean(1)
    # Conditional interval, four designed rule families are fixed. Resample
    # paired target examples inside each rare combination and repeated source
    # updates inside each common combination, preserving all crossed evaluations.
    boots = []
    for _ in range(1000):
        sample = np.zeros((4,4))
        for f in range(4):
            targets = np.flatnonzero(families == f)
            target = rng.choice(targets,len(targets),replace=True)
            for g in range(4):
                src = np.flatnonzero(FAMILIES[sources]==g)
                if f==0:
                    if g==0: source_sets=[]
                    source_sets.append(rng.choice(src,len(src),replace=True))
                sample[g,f] = diff[np.ix_(source_sets[g],target)].mean()
        boots.append(sample[same].mean()-sample[~same].mean())
    out = args.out / f"transfer{suffix}_s{args.seed}_at{state['step']}"
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out/'per_example.npz', source=sources, repeat=draws, source_rows=batch_rows,
                        target_base_id=valid['base_id'][rows], target_combo=valid['combo'][rows],
                        before_nll=before, zero_step_nll=zero, delta_nll=diff)
    dump(out/'result.json', dict(shared_checkpoint=str(source),sha256=sha(source),
          shared_step=state['step'],samples_per_step=args.batch,lr=config['peak_lr'],replicates=args.repeats,
          same_family_delta_nll=float(eff[same].mean()),other_family_delta_nll=float(eff[~same].mean()),
          same_minus_other_nll=float(eff[same].mean()-eff[~same].mean()),
          conditional_paired_ci=np.quantile(boots,[.025,.975]).tolist(),
          zero_gradient_momentum_delta_nll=float((zero-before).mean()),source_by_target=matrix))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--checkpoint-step',type=int,default=500)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--eval-batch',type=int,default=64)
    parser.add_argument('--repeats',type=int,default=8)
    parser.add_argument('--out',type=Path,default=ROOT/'experts')
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--hint',action='store_true')
    parser.add_argument('--endpoint',action='store_true')
    parser.add_argument('--uniform-mapping',action='store_true')
    run(parser.parse_args())
