"""Atomically publish an independent experiment or a dependency-gated trial."""
import argparse
import json
import os
from pathlib import Path
import tempfile

QUEUE = Path('/data/250010109/MoE_Router/experiments/1201_spectral_training/queue')
def enqueue(name, args, requires=()):
    path=QUEUE/(name+'.task')
    task=dict(args=list(args),requires=list(requires))
    if path.exists():
        if json.loads(path.read_text()) != task:
            raise ValueError(f'Conflicting trial specification: {name}')
        return
    with tempfile.NamedTemporaryFile('w', dir=QUEUE, delete=False) as f:
        json.dump(task,f)
        staged=f.name
    os.replace(staged,path)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--after',action='append',default=[])
    parser.add_argument('argv',nargs=argparse.REMAINDER)
    a=parser.parse_args()
    enqueue(a.name,a.argv,a.after)
