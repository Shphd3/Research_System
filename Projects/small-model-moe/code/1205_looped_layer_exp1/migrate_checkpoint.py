"""Verify and convert a one-rank continuation cursor for a two-rank run."""
import argparse
import hashlib
import json
from pathlib import Path
from itertools import product

import torch

from experiment1 import TokenSequences, train_batch


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as reader:
        while part := reader.read(8 << 20):
            digest.update(part)
    return digest.hexdigest()


def main(root):
    folder = root / 'migration_step4200'
    source = folder / 'local_1rank.pt'
    ck = torch.load(source, map_location='cpu', weights_only=False, mmap=True)
    args, cfg, state = (ck[name] for name in ('args', 'config', 'state'))
    step, micro = state['step'], args['micro_batch']
    assert step == 4200 and micro == 4 and args['batch_size'] == 64
    assert state['loops'] == 1 and state['stage_step'] == step and set(state['history']) == {1000, 2000, 3000, 4000}
    assert state['finished'] is None and state['micro_step'] * micro == step * 64
    assert len(ck['optimizer']['state']) == len(ck['model']) == 15
    data = root / 'input/bins'
    digest = sha(data / 'manifest.json')
    assert digest == json.loads((root / 'receipts/data_freeze.json').read_text())['manifest_sha256']
    seqs = TokenSequences(str(data), 'train', cfg['context'])
    chunk = {n: 64 // (micro * n) for n in (1, 2)}
    prior, target = state['micro_step'], step * chunk[2]
    assert prior * micro == target * micro * 2
    def batch(rank_count, start):
        return torch.cat([train_batch(seqs, start + j, rank, rank_count, micro)
                          for j, rank in product(range(chunk[rank_count]), range(rank_count))])
    one, two = batch(1, prior), batch(2, target)
    assert one.shape == (64, 4097) and torch.equal(one, two)
    state['micro_step'] = target
    out = folder / 'resume_2rank.pt'
    tmp = out.with_suffix('.tmp')
    torch.save(ck, tmp)
    tmp.replace(out)
    proof = torch.load(out, map_location='cpu', weights_only=False, mmap=True)
    assert proof['state'] == state and proof['config'] == cfg and proof['args'] == args
    for key, v in ck['model'].items():
        assert torch.equal(proof['model'][key], v), key
    for key, v in ck['optimizer']['state'].items():
        for name, tensor in v.items():
            assert torch.equal(proof['optimizer']['state'][key][name], tensor), (key, name)
    receipt = dict(status='PASS', optimizer_step=step, effective_targets=step * 64 * cfg['context'],
                   world_size_before=1, world_size_after=2, prior_micro_step=prior, target_micro_step=target,
                   next_sequence_cursor=step * 64, next_batch_sha256=hashlib.sha256(one.numpy().tobytes()).hexdigest(),
                   input_checkpoint_sha256=sha(source), migrated_checkpoint_sha256=sha(out),
                   manifest_sha256=digest)
    (folder / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    main(p.parse_args().root)
