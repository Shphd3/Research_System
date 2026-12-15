"""Decompose held-out rare-token NLL for the paired E06 continuation endpoints."""
import csv
import fcntl
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from train import LM, Windows, autocast


ROOT = Path("/data/250010109/MoE_Router/experiments/1203_attention_encoder_split")
RUNS = ROOT / "conflict_train"


@torch.inference_mode()
def score(folder, device):
    config = json.loads((folder / 'config.json').read_text())
    args = SimpleNamespace(**config['original_args'])
    data = Windows(args)
    assert data.identity['train_count_vector_sha256'] == config['data']['initial_prefix_frequency_sha256']
    original = json.loads((ROOT / 'runs' / f'pre_e4_s{args.seed}' / 'result.json').read_text())
    assert data.identity == original['data']
    record = json.loads((folder / 'result.json').read_text())
    checkpoint = folder / 'final.pt'
    with checkpoint.open('rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(8 << 20), b''):
            digest.update(chunk)
    assert digest.hexdigest() == record['final_checkpoint_sha256']
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert state['step'] == record['end_step']
    model = LM(args)
    model.load_state_dict(state['model'])
    del state
    model.to(device).eval()
    rare = torch.as_tensor(data.bins == 1, device=device)
    rare_ids = torch.where(rare)[0]
    totals = torch.zeros(3, device=device, dtype=torch.float64)
    count = 0
    with autocast(device):
        for i in range(args.eval_batches):
            x, y = data.batch_at('val', i, device)
            keep = rare[y]
            logits = model(x)[keep].float()
            log_z = logits.logsumexp(dim=1)
            log_z_tail = logits.index_select(1, rare_ids).logsumexp(dim=1)
            correct = logits.gather(1, y[keep][:, None]).flatten()
            losses = torch.stack((log_z - log_z_tail, log_z_tail - correct, log_z - correct))
            totals += losses.sum(dim=1, dtype=torch.float64)
            count += len(correct)
    in_group, within_group, nll = (totals / count).tolist()
    expected = record['validation'][-1]['metrics']['tail']
    assert expected['count'] == count == 14139
    assert abs(expected['nll'] - nll) < 1e-5 and abs(in_group + within_group - nll) < 1e-6
    return dict(seed=config['seed'], arm=config['arm'], tail_type_count=len(rare_ids),
                tail_targets=count, tail_group_nll=in_group, conditional_nll=within_group,
                tail_nll=nll, original_tail_nll=expected['nll'], checkpoint_sha256=digest.hexdigest())


if __name__ == '__main__':
    torch.set_num_threads(1)
    with (ROOT / 'local_mig.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device('cuda')
        rows = [score(RUNS / f'{arm}_s{seed}', device)
                for seed in (17, 29, 43) for arm in ('adamw', 'projected')]
    dest = RUNS / 'tail_probability.csv'
    tmp = dest.with_suffix('.tmp.csv')
    with tmp.open('w') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(dest)
    print(dest)
