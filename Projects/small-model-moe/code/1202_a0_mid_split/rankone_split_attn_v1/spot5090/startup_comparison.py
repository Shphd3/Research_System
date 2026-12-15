"""Write an A0 matched-token startup comparison using completed log records only."""
import csv
import json
import math
from pathlib import Path

root=Path('/data/250010109/MoE_Router/experiments/1202_a0_mid_split/spot5090')
history=root/'formal/history.jsonl'
cfg=json.loads((root/'release/configs/a0_8l_mid_split_hier_qo_submit.json').read_text())
records=[]
if history.is_file():
    for line in history.open():
        if line.endswith('\n'):
            records.append(json.loads(line))
by_step={r['step']:r for r in records if r['event']=='train' and r['step']<=20}
if by_step:
    baseline=Path(cfg['a0_reference']['source_dir'])/'runs/A0/metrics.jsonl'
    pairs=[]
    for line in baseline.open():
        other=json.loads(line)
        step=other['optimizer_step']
        if step>max(by_step):break
        if step not in by_step:continue
        row=by_step[step]
        assert row['training_tokens_seen']==other['tokens_seen']
        if row['batch_mask_sha256'] is not None:assert row['batch_mask_sha256']==other['global_sample_mask_sha256']
        assert abs(row['learning_rate']-other['learning_rate'])<1e-12
        pairs.append(dict(step=step,tokens=row['training_tokens_seen'],e05_nll=row['train_nll'],
                          a0_nll=other['lm_loss'],delta_nll=row['train_nll']-other['lm_loss'],
                          grad_before_clip=row['grad_norm'],tokens_per_second=row['tokens_per_second'],
                          peak_allocated_gib=row['peak_allocated_gib'],peak_reserved_gib=row['peak_reserved_gib']))
    assert len(pairs)==len(by_step)
    with (root/'receipts/first20_a0.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=pairs[0].keys());w.writeheader();w.writerows(pairs)
    print(pairs[-1])
for event in records:
    if event['event']=='hard_top1_task_probe':
        layers=[l for row in event['rows'] for l in row['layers'].values()]
        norms=[n for layer in layers for name in ('router_down','router_up') for n in layer['gradient_norms'][name]]
        print('task-only hard probe',event['at_update'],event['mode'],event['status'],min(norms),max(norms))
