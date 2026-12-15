"""Entry and receipts for each bounded 4x5090 stage."""
import json, os, time, sys, traceback, platform
from pathlib import Path
import torch
import numpy as np
from attention_inputs import hide_unavailable_extensions

OUT,ROOT=map(Path,(os.environ['OUT'],os.environ['ROOT']))
rank=int(os.environ['GPU_ID'])
stage=os.environ['STAGE']
def save(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n')
    tmp.replace(p)
def main():
    hide_unavailable_extensions()
    import transformers
    from torch.utils.tensorboard import SummaryWriter
    t=time.monotonic()
    assert torch.cuda.device_count()==4
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    gpu=torch.cuda.get_device_properties(rank)
    assert '5090' in gpu.name and (gpu.major,gpu.minor)==(12,0)
    torch.manual_seed(121500+rank)
    torch.backends.cuda.matmul.allow_tf32=False
    a=torch.randn(128,128,device='cuda',requires_grad=True)
    loss=(a @ a.T).square().mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(a.grad).all()
    header=dict(stage=stage,rank=rank,device=gpu.name,memory=gpu.total_memory,cap=[gpu.major,gpu.minor],
                torch=torch.__version__,cuda=torch.version.cuda,hf=transformers.__version__,python=platform.python_version(),
                host=platform.node(),utc=time.strftime('%FT%TZ',time.gmtime()),kernel_loss=loss.item())
    print(header)
    save(OUT/f'start{rank}.json',header)
    if stage=="guard":
        from guard import work
    elif stage=="word":
        from word_eval import work
    elif stage=="deploy":
        from deploy import work
    elif stage=="repair":
        from repair import work
    elif stage=="serve":
        from serve import work
    elif stage=='pcverify':
        from pc2 import work
    elif stage.startswith('pc'):
        from pc import work
    elif stage=='checkreal':
        from controls import run_control as work
    elif stage=="ranks":
        from ranks import work
    elif stage.startswith("mod"):
        from modulate import work
    elif stage.startswith("large"):
        from native import work
    elif stage=="collapse":
        from collapse import work
    elif stage=="steps":
        from steps import work
    elif stage=='transfer':
        from transport import work
    elif stage.startswith('syn'):
        from synthetic import work
    elif stage.startswith('qa') or stage.startswith('ntp') or stage.startswith('rep'):
        from real import work
    elif stage.startswith('new'):
        from s2 import work
    else:
        raise ValueError(stage)
    result=work(ROOT,OUT,rank,stage)
    torch.cuda.synchronize()
    result.update(peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t)
    print('done',rank,str(result)[:470])
    save(OUT/f'end{rank}.json',result)
if __name__=='__main__':main()
