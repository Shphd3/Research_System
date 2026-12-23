"""Check a complete isolated LoopA base capacity and restart run before long training."""
import hashlib
import json
import math
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def qualify(root, mb, reference, status):
    device_job = read(status)
    stage = root / f'smoke{mb}'
    cfg = read(stage / 'config.json')
    old = read(reference / 'config.json')
    require(device_job['state'] == 'SUCCEEDED', 'Smoke job not complete')
    role, = device_job['roles']
    require(role['resource_spec'][0]['name'] == 'n12lp.nn.i10a.2' and
            device_job['scheduling']['quota_type'] == 'SPOT' and role['total_replicas'] == 1 and
            f'bash src/launch.sh smoke {mb} ' in role['startup_script'] and str(root) in role['startup_script'],
            'Wrong qualification job')
    require(cfg['micro_batch'] == mb and cfg['eval_batch'] == 8 and cfg['smoke_mode']
            and cfg['arms'] == ['base'] and cfg['world_size'] == 2, 'Wrong topology or stage')
    require(cfg['data_sha256'] == old['data_sha256'], 'Data changed')
    for name, sha in cfg['source_sha256'].items():
        require(hashlib.sha256((root / 'src' / name).read_bytes()).hexdigest() == sha, name)
    m = cfg['model']
    require({k for k,v in old['model'].items() if m[k] != v} == {'kv_refresh_loops'}
            and m['kv_refresh_loops'] == [1,2,4,7] and m['stride'] == 1
            and m['residual'] == 384 and not any(m[k] for k in ['kv_rank','ngram','aux_ntp']), 'Base model mismatch')
    saved, ref = read(stage / 'smoke.json'), read(reference / 'smoke.json')
    require(all(saved[k] == ref[k] for k in ['initial_model_sha256','row_indices','input_sha256']), 'First batch or init')
    require(saved['checkpoint_roundtrip'] and saved['tensorboard_verified'] and saved['passed'], 'First step')
    segments = sorted((stage / 'base').glob('from_*.jsonl'))
    require(len(segments)==2, 'Expected start and restart')
    for f, start, end in zip(segments,[0,2],[2,3],strict=True):
        init,*train,ev = map(json.loads,f.read_text().splitlines())
        require(init['resume_step']==start and init['through']==end and init['local_accum']*mb==64
                and init['initial_model_sha256']==ref['initial_model_sha256'],'Resume or local batch')
        require([r['step'] for r in train]==list(range(start+1,end+1)), 'Update sequence')
        for r in train:
            require(r['event']=='train' and r['effective_tokens']==130944 and r['raw_tokens']==131072
                    and r['tokens_seen']==130944*r['step'] and math.isfinite(r['loss'])
                    and math.isfinite(r['grad_norm']) and r['grad_norm']>0, 'Invalid step')
        require(ev['event']=='smoke_eval' and ev['step']==end and ev['eval_targets']==32736
                and sum(ev['bucket_targets'])==32736 and math.isfinite(ev['loss']), 'Invalid eval')
    measurements = []
    for rank in (0,1):
        rows = [json.loads(line) for f in sorted(stage.glob(f'memory_rank{rank}_*.jsonl'))
                for line in f.read_text().splitlines()]
        require([(r['phase'],r['step']) for r in rows]==[('train',1),('train',2),('smoke_eval',2),
                                                        ('train',3),('smoke_eval',3)],'Incomplete memory trace')
        for r in rows:
            total=r['device_total_bytes']
            require(r['rank']==rank and total > 0 and 0<r['max_memory_allocated']<=r['max_memory_reserved'],
                    'Invalid memory record')
            require(r['max_memory_reserved'] < 0.9*total and r['free_bytes']>=0.1*total,
                    f"Insufficient headroom rank {rank} step {r['step']}")
        measurements.append(dict(rank=rank,peak_alloc_GiB=max(r['max_memory_allocated'] for r in rows)/2**30,
                                 peak_reserved_GiB=max(r['max_memory_reserved'] for r in rows)/2**30,
                                 min_free_GiB=min(r['free_bytes'] for r in rows)/2**30,
                                 total_GiB=rows[0]['device_total_bytes']/2**30))
    require((stage / 'checkpoint.pt').stat().st_size>0, 'Missing rolling checkpoint')
    return dict(job=device_job['name'], micro_batch=mb, passed=True, memory=measurements,
                release=hashlib.sha256((root/'receipts/release.sha256').read_bytes()).hexdigest())


if __name__=='__main__':
    print(json.dumps(qualify(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4])),indent=2))
