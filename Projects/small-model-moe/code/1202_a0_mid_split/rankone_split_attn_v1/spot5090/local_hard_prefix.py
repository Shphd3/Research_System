"""Independent five-update serial-lane replay, then a CE-only forced hard diagnostic."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch.distributed as dist

root=Path('/data/250010109/MoE_Router/experiments/1202_a0_mid_split/spot5090')
sys.path.insert(0,str(root/'release'))
import a0_formal
from hard_top1_probe import measure
from train import resolve_config
config=str(root/'release/configs/a0_8l_mid_split_hier_qo_submit.json')
cfg=resolve_config(Path(config))
original=a0_formal.optimizers
holder=[]
def capture(model,cfg):
    holder.append(model)
    return original(model,cfg)
a0_formal.optimizers=capture
os.environ['A0_PRECHECK_SERIAL_LANES']='1'
r=root/'local_real5'
a0_formal.run(cfg,argparse.Namespace(config=config, stop_after_step=5,out_dir=str(r),resume=None))
model,=holder
_,dataset_cls,*_=a0_formal.import_native(cfg)
data=dataset_cls(cfg['data']['validation_view'],cfg['model']['max_seq_len'])
with TemporaryDirectory() as tmp:
    dist.init_process_group('gloo',init_method='file://'+tmp+'/rendezvous',world_size=1,rank=0)
    try:
        x,y=data[0]
        row=measure(model,x[None].cuda(),y[None].cuda(),cfg['model']['hier_qo_experts']['hard_after_steps'],6)
        row.update(source='local H100 MIG, four A0 lanes replayed serially for five updates',sample='validation document 0, prefix 128 tokens')
        a0_formal.write(r/'hard_top1_task_probe.json',row)
        print('Real CE hard Top-1:',row['status'],flush=True)
    finally:dist.destroy_process_group()
