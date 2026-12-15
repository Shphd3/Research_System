"""Strict CPU state-dict reload of every terminal training checkpoint."""
import csv
import os
from pathlib import Path
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION','python')
os.environ['OPENBLAS_NUM_THREADS']='1'
import torch
from micro_model import MicroDecoder,ARMS
from data_panel import ROOT as DATA
from qwen_experts import Expert,ARMS as QARMS
from a_model import QKVUpdate,LAYERS

RUN=DATA.parent;RESULTS=RUN/'results'
torch.set_num_threads(2)


def verify(rows,path,module,state,arm,seed):
    module.load_state_dict(state,strict=True)
    n=sum(x.numel() for x in state.values() if isinstance(x,torch.Tensor))
    finite=all(torch.isfinite(x).all().item() for x in state.values() if x.is_floating_point())
    if not finite:raise ValueError(path)
    rows.append(dict(path=str(path),arm=arm,seed=seed,tensor_count=len(state),scalar_count_in_state=n,
                     all_floating_values_finite=finite,strict_reload=True))


def main():
    rows=[]
    for a in ARMS:
        decoder=MicroDecoder(a,17)
        for s in (17,29,43):
            path=RESULTS/'micro'/f'{a}_{s}'/'model.pt'
            verify(rows,path,decoder,torch.load(path,map_location='cpu',weights_only=True),a,s)
            if a=='G5cluster':
                enc=path.with_name('cluster_encoder.pt')
                verify(rows,enc,decoder,torch.load(enc,map_location='cpu',weights_only=True),'warmup_encoder',s)
    for s in (17,29,43):
        p=RESULTS/'qwen'/f'course_{s}'/'adapter.pt';c=torch.load(p,map_location='cpu',weights_only=True)
        adapters=torch.nn.ModuleDict({str(i):QKVUpdate(c['rank'],s+i) for i in LAYERS})
        verify(rows,p,adapters,c['state'],'qwen_course',s)
        for a in QARMS:
            p=RESULTS/'qwen'/f'experts_{s}'/a/'model.pt'
            verify(rows,p,Expert(a,s),torch.load(p,map_location='cpu',weights_only=True)['state'],'qwen_'+a,s)
    assert len(rows)==54
    with (RUN/'receipts/checkpoint_reloads.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),'strict CPU re-loads')
if __name__=='__main__':main()
