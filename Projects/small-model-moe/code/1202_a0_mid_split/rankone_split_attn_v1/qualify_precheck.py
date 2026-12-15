"""Retain five real updates and verify their identity before any submission."""
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
root=HERE/'audit'
dest=root/'real5_final'
tmp=Path('/tmp/precheck_a0_split')
config=HERE/'configs/a0_8l_mid_split_hier_qo_submit.json'
cfg=json.loads(config.read_text())
history=[json.loads(l) for l in (tmp/'history.jsonl').read_text().splitlines()]
rows=[e for e in history if e['event']=='train']
grad=next(e['groups'] for e in history if e['event']=='first_step_gradients')
receipt=json.loads((tmp/'run_status.json').read_text())
assert receipt['status']=='PRECHECK_COMPLETE' and receipt['step']==5
assert [e['step'] for e in rows]==[1,2,3,4,5] and rows[-1]['training_tokens_seen']==1310720
assert all(e['valid_targets']==262144 and math.isfinite(e['train_nll']) and 0<e['grad_norm']<math.inf and e['tokens_per_second']>0 for e in rows)
assert rows[-1]['train_nll']<rows[0]['train_nll']
assert all(math.isfinite(g['total']) and g['total']>0 for k,g in grad.items() if k in {'q_leaves','o_leaves','router'})
assert max(r['peak_reserved_gib'] for r in rows)<rows[-1]['device_total_gib']
base=Path(cfg['a0_reference']['source_dir'])
with (base/'runs/A0/metrics.jsonl').open() as f:
    canonical=[json.loads(next(f)) for _ in range(5)]
with (base/'audit/dense10b_expected_fingerprints.json').open() as f:
    signatures=json.load(f)
for i,r in enumerate(rows):
    assert r['batch_mask_sha256']==signatures[i][0] and abs(r['learning_rate']-canonical[i]['learning_rate'])<1e-12
assert len(set(cfg['model']['split_attention']['target_layers']))==4 and not cfg['model']['shared_kv_pool']['enabled']
assert history[0]['config_sha256']==hashlib.sha256(config.read_bytes()).hexdigest()
dest.mkdir(exist_ok=True)
for name in ('history.jsonl','run_status.json','resolved_config.json'):
    shutil.copyfile(tmp/name,dest/name)
with (dest/'five_steps.csv').open('w',newline='') as f:
    fields=['step','training_tokens_seen','train_nll','baseline_nll','grad_norm','learning_rate','tokens_per_second','peak_allocated_gib','peak_reserved_gib','batch_mask_sha256']
    writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader()
    for r,b in zip(rows,canonical):writer.writerow(dict(r,baseline_nll=b['lm_loss']))
result=dict(**{"pass":True},config_sha256=history[0]['config_sha256'],start=history[0],training=rows,gradients=grad,
            status=receipt,final_reserved_free_gib=rows[-1]['device_total_gib']-rows[-1]['peak_reserved_gib'],
            runtime_policy="identical for precheck and formal; recompute only split layers 2-5",
            decomposition="global preclip total gradient minus isolated weighted auxiliary gradient accumulated on the same graph",
            ddp=json.loads((root/'hybrid_final_4rank_gloo.json').read_text()))
(dest/'gate3.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
