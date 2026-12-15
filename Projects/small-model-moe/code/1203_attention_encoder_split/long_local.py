"""Schedule E06's independent two-seed, 4.19M-target local MIG confirmation."""
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

BASE=Path('/data/250010109/MoE_Router/experiments/1203_attention_encoder_split')
OUT=BASE/'long_local'
VIEW=Path('/data/250010109/training_data_views/dclm_pair_v1')
TRAIN=VIEW/'train/global-shard_01_of_10/local-shard_0_of_10_shard_00000003_processed.bin'
VAL=VIEW/'validation/validation.bin'
SEEDS=(97,109)
ARMS=('dense_wide','pre_e4','post_e4','dense_narrow','pre_e8','sharedkv_pre_e4')


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path,obj):
    temp=path.with_suffix('.tmp.json');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(temp,path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as src:
        for piece in iter(lambda:src.read(4<<20),b''):
            h.update(piece)
    return h.hexdigest()


def preflight():
    if len(list((BASE/'producer').glob('*/result.json')))!=8:
        raise RuntimeError('Previous local producer study is not complete')
    strict=json.loads((OUT/'receipts/strict.json').read_text());assert not strict['selected_required_failures']
    assert len(strict['assets'])==3 and all(a['strict_passed'] for a in strict['assets'])
    manifest=json.loads((VIEW/'manifest.json').read_text());entry=next(e for e in manifest['training_files'] if e['relative_path']==str(TRAIN.relative_to(VIEW/'train')))
    assert Path(entry['source_path']).resolve()==TRAIN.resolve() and entry['size_bytes']==TRAIN.stat().st_size
    producer=Path(str(TRAIN).replace('00000003_','00000002_'));prior=Path(str(TRAIN).replace('00000003_','00000000_'))
    assert len({p.resolve() for p in (TRAIN,producer,prior,VAL)})==4 and TRAIN.stat().st_size>4194305*4
    reference=json.loads((BASE/'receipts/paired_data_preflight.json').read_text());assert sha(VAL)==reference['rows']['validation']['sha256']
    assert torch.cuda.device_count()==1;name=torch.cuda.get_device_name(0);free,total=torch.cuda.mem_get_info()
    assert 'MIG 3g.40gb' in name and free>28*2**30
    data=np.memmap(TRAIN,mode='r',dtype='<u4')[:4194305];assert data.max()<151936
    config={'registered_utc':now(),'train':str(TRAIN),'val':str(VAL),'train_source':str(TRAIN.resolve()),'val_source':str(VAL.resolve()),
            'train_file_sha256':sha(TRAIN),'val_file_sha256':reference['rows']['validation']['sha256'],
            'train_prefix_le_u32_sha256':hashlib.sha256(data.tobytes()).hexdigest(),'train_prefix_minmax':[int(data.min()),int(data.max())],
            'manifest_sha256':sha(VIEW/'manifest.json'),'trainer_sha256':sha(OUT/'source/train.py'),
            'strict_sha256':sha(OUT/'receipts/strict.json'),'hardware':name,'visible_gpus':1,'gpu_mem_free_before':free,'gpu_total':total,
            'arms':ARMS,'seeds':SEEDS,'steps':2048,'batch':16,'seq':128,'eval_every':256,'eval_batches':32,
            'prediction':'Compare pre/post matched reads on new DCLM samples; tail/overall compared jointly. Greater width or more experts can compete.',
            'thresholds':'First observed joint all/tail validation NLL at or below same-seed wide model step 1024 and step 2048; budget censor if unreachable.',
            'endpoint':'4,194,304 packed next-token targets per model; two shuffled orders of the same source prefix. Bridge to shorter suite, overlapping validation corpus.'}
    save(OUT/'receipts/preflight.json',config)


def summarize(conf):
    rows=[]
    for seed in SEEDS:
        wide=json.loads((OUT/f'dense_wide_{seed}/result.json').read_text());points={v['step']:v['metrics'] for v in wide['validation']}
        reference=None
        for arm in ARMS:
            path=OUT/f'{arm}_{seed}'
            r=json.loads((path/'result.json').read_text()); assert r['updates']==2048 and r['tokens']==4194304
            assert (path/'final.pt').is_file() and r['data']['train_prefix_le_u32_sha256']==conf['train_prefix_le_u32_sha256']
            hashes=[r['data'][k] for k in ('train_order_sha256','val_selected_le_u32_sha256','train_count_vector_sha256')]
            if reference is None: reference=hashes
            assert hashes==reference
            curve=r['validation']; assert [v['step'] for v in curve]==list(range(0,2049,256))
            metrics=curve[-1]['metrics'];row=dict(seed=seed,arm=arm,parameters=r['parameters'],tokens=r['tokens'],
               train_seconds=r['train_seconds'],eval_seconds=r['eval_seconds'],tokens_per_train_second=r['tokens_per_train_second'],
               all_last=metrics['all']['nll'],tail_last=metrics['tail']['nll'],tail_count=metrics['tail']['count'],eval_count=metrics['all']['count'])
            for step in (1024,2048):
                threshold=points[step];hits=[v for v in curve if all(v['metrics'][g]['nll']<=threshold[g]['nll'] for g in ('all','tail'))];
                row[f'joint_wide_{step}_tokens']=hits[0]['tokens'] if hits else None
                row[f'joint_wide_{step}_seconds']=hits[0]['train_seconds'] if hits else None
            rows.append(row)
    with (OUT/'paired.csv').open('w') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(OUT/'receipts/complete.json',dict(finished_utc=now(),total_observations=sum(r['tokens'] for r in rows),jobs=len(rows),paired_sha256=sha(OUT/'paired.csv')))


def main():
    (OUT/'receipts').mkdir(exist_ok=True,parents=True);(OUT/'source').mkdir(exist_ok=True)
    with (BASE/'local_mig.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train_source=Path(__file__).with_name('train.py');frozen=OUT/'source/train.py'
        if frozen.is_file():
            assert sha(frozen)==sha(train_source)
        else:
            shutil.copy2(train_source,frozen)
        if not (OUT/'receipts/preflight.json').exists():preflight()
        conf=json.loads((OUT/'receipts/preflight.json').read_text()); assert conf['trainer_sha256']==sha(frozen)
        # Alternate ordering between seeds to reduce a family-order timing artifact.
        for seed,order in [(SEEDS[0],ARMS),(SEEDS[1],tuple(reversed(ARMS)))]:
            for arm in order:
                folder=OUT/f'{arm}_{seed}';folder.mkdir(exist_ok=True)
                args=[sys.executable,'-u',str(frozen),'--arm',arm,'--seed',str(seed),'--steps','2048','--batch','16','--seq','128','--eval-every','256','--eval-batches','32',
                      '--vocab','151936','--dtype','uint32','--train-bin',str(TRAIN),'--val-bin',str(VAL),'--out',str(folder),'--device','cuda']
                save(OUT/'receipts/current.json',dict(started_utc=now(),launcher_pid=os.getpid(),arm=arm,seed=seed,argv=args))
                print(now(),arm,seed,flush=True)
                with (folder/'stdout.log').open('a',buffering=1) as console:
                    subprocess.run(args,stdout=console,stderr=subprocess.STDOUT,check=True)
        summarize(conf)


if __name__=='__main__':main()
