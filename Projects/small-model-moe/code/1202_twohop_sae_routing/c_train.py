"""Execute one Track C stage on a single allocated GPU, with held-out method selection."""
import argparse
import json
import os
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION','python')
import torch
from c_common import SEEDS, ROOT, folder, EndpointBase, DATA, OLD, atomic, sha
from c_prepare import prepare


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=SEEDS,required=True)
    parser.add_argument('--panel',choices=('endpoint','full'),default='endpoint')
    parser.add_argument('--phase',choices=('prepare','train'),required=True)
    parser.add_argument('--arm',choices=('sae','random','oracle','gate8','gate_random','c3','c3_random','all'),default='all')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(args.seed)
    path=folder(args.panel,args.seed);path.mkdir(parents=True,exist_ok=True)
    if args.panel=='full':
        gate=json.loads((ROOT/'A'/'gate.json').read_text())
        if not gate['passed']:raise RuntimeError('A1 gate has not passed.')
        from c_full import FullBase
        model=FullBase(gate,args.seed)
    else:
        model=EndpointBase(args.seed)
    from split_model import MODEL
    identity=dict(panel=args.panel,seed=args.seed,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                  checkpoint=str(MODEL), input_hashes={s:sha(DATA/(s+'.npz')) for s in ('train','val','test')},
                  training_prefix='no family token in any arm',readout='float32 final whole vocabulary, TF32 disabled',
                  warmup=150,expert_steps=500,expert_batch=32,dictionary='fresh top16/2048')
    if args.panel=='full':identity['gate']=gate
    atomic(path/'configuration.json',identity)
    if args.phase=='prepare':prepare(model,args.panel,args.seed)
    else:
        from c_experts import train
        train(model,args.panel,args.seed,args.arm)
    print('complete',vars(args),flush=True)


if __name__=='__main__': main()
