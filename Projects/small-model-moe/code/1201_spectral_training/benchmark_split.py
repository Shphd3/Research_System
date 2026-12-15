"""Measure all four training paths serially on one physical device and identical 32x32 prefixes."""
import gc
import json
import os
import time
import numpy as np
import torch
from torch.nn import functional as F
from train_split import ROOT,Panel,dump
from split_model import SplitModel


def bench():
    torch.set_num_threads(2)
    data=Panel(ROOT/'data'/'train.npz')
    rng=np.random.default_rng(17)
    steps=40;warm=8;batch=32
    ids,lens,y=data.batch(rng.permutation(len(data))[:(steps+warm)*batch],'cuda')
    records=[]
    for arm in 'ACDB':
        model=SplitModel(arm,17,torch.bfloat16,'cuda')
        state=torch.load(ROOT/'split'/f'{arm}_s17'/'ckpt_000500.pt',map_location='cpu',weights_only=True)
        model.load_adapter(state['adapters'])
        params=[p for p in model.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=0.,weight_decay=0.)
        torch.cuda.synchronize()
        for i in range(steps+warm):
            if i==warm:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
            ix=slice(batch*i,batch*(i+1));opt.zero_grad(set_to_none=True)
            out=model.logits(ids[ix],lens[ix]);loss=F.cross_entropy(out,y[ix])
            loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        torch.cuda.synchronize();elapsed=time.monotonic()-start
        records.append(dict(arm=arm,seconds=elapsed,measured_updates=steps,input_tokens=steps*batch*32,
            nonpadding_input_tokens_per_s=steps*batch*32/elapsed,peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30))
        del model,opt,params,out,loss
        gc.collect();torch.cuda.empty_cache()
    out=ROOT/'split_analysis';out.mkdir(parents=True,exist_ok=True)
    dump(out/'matched_training_cost.json',dict(sequential_order='ACDB',gpu=torch.cuda.get_device_name(),
       visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,precision='bf16',
       batch=32,prefix_length=32,adapter_checkpoint='seed 17, update 500',warmup_steps_per_arm=warm,optimizer='AdamW lr 0 for timing only; no checkpoint changes',
       metrics=records))
    print(json.dumps(records),flush=True)


if __name__=='__main__':bench()
