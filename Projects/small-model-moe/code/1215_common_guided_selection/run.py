"""Stage gates for E10. Only the dev and engineering worlds exist initially."""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

from data import DEV,CONFIRM,load_world,sha,write
from engine import train,smoke,evaluate
from swap import swap

def read(f):
    return json.loads(f.read_text())

def runtime(device):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.use_deterministic_algorithms(True)
    assert not sys.flags.optimize
    if device=='cuda':
        assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
        assert torch.cuda.get_device_properties(0).total_memory>72*1024**3
    return dict(host=socket.gethostname(),pid=os.getpid(),python=sys.version,numpy=np.__version__,
                torch=str(torch.__version__),cuda=torch.version.cuda,device=device,
                gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
                image=os.getenv('IMAGE_URL'),profile=os.getenv('RESOURCE_PROFILE'),
                tf32=False,dtype='float32',deterministic=True)

def preflight(base,seeds):
    hashes=read(base/'manifest.json')
    assert all(sha(base/file)==digest for file,digest in hashes.items())
    return {seed:load_world(base/str(seed))[2]['valid'] for seed in seeds}

def run_arm(base,path,seed,arm,device,do_swap):
    work=path/str(seed)/arm
    material=load_world(base/str(seed))
    net,record=train(work,seed,arm,material,device)
    if arm in 'UD':
        metrics=evaluate(work,net,material[1],device)
        if arm=='U':
            record.update(base_pass=metrics['regular']['raw']['hit']>=.5 and metrics['regular']['raw']['answer']>=.7)
            if do_swap:
                frame,stat=swap(net,material[1],device,seed)
                frame.to_parquet(work/'swap.parquet',index=False)
                write(work/'swap.json',stat)
                record['swap_qualified']=stat['qualified']
                print('SWAP',seed,'qualified',stat['qualified'],flush=True)
    write(work/'completed.json',record)
    return record

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--revision',choices=['v0.1'],required=True)
    ap.add_argument('--stage',choices=['preflight','smoke','dev','confirm','summarize'],required=True)
    ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args()
    stage=args.stage
    root=args.root
    device='cpu' if stage in ('preflight','summarize') else 'cuda'
    env=runtime(device)
    print('ENV',env,flush=True)
    base=root.parent/'inputs'
    dev=base/'dev'
    if stage=='preflight':
        write(root/'checks.json',dict(inputs=preflight(dev,[81000,*DEV]),environment=env))
    elif stage=='smoke':
        assert all(read(root/'checks.json')['inputs'].values())
        out=root/'smoke'
        out.mkdir()
        write(out/'environment.json',env)
        smoke(dev,out,device)
    elif stage=='dev':
        assert read(root/'smoke/smoke.json')['passed']
        out=root/'dev'
        out.mkdir()
        write(out/'environment.json',env)
        main={seed:run_arm(dev,out,seed,'U',device,True) for seed in DEV}
        gate=dict(ready=all(r['base_pass'] for r in main.values()),
                  H3=all(r['swap_qualified'] for r in main.values()),H1=False,
                  worlds={k:v['base_pass'] for k,v in main.items()})
        write(root/'basis.json',gate)
        print('BASIS',gate,flush=True)
        if gate['ready']:
            useful=[]
            for seed in DEV:
                results={a:run_arm(dev,out,seed,a,device,False) for a in 'PCD'}
                assert len({r['init'] for r in (main[seed],results['P'],results['C'])})==1
                times=[results[a]['cross']['80'] for a in 'PC']
                useful.append(times not in ([None,None],[4096,4096]))
            gate['H1']=all(useful)
        write(root/'dev.json',gate)
        print('DEV END',gate,flush=True)
    elif stage=='confirm':
        gate=read(root/'dev.json')
        assert gate['ready']
        out=root/'confirm'
        out.mkdir()
        write(out/'environment.json',env)
        inputs=base/'confirm'
        write(out/'checks.json',preflight(inputs,CONFIRM))
        for seed in CONFIRM:
            runs={arm:run_arm(inputs,out,seed,arm,device,gate['H3'])
                  for arm in ('UPCD' if gate['H1'] else 'UD')}
            assert len({rec['init'] for a,rec in runs.items() if a!='D'})==1
        write(root/'confirmed.json',dict(seeds=list(CONFIRM),gates=gate))
    else:
        from decisions import summarize
        summarize(root)

if __name__=='__main__':
    main()

