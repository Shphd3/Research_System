"""Post-hoc CPU-only diagnostic. Use a single native softmax backward per question for four projections."""
import os,sys,math,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as fn
import attention_inputs as native
native.hide_unavailable_extensions()
from telemetry import save_state,write_json
from qwen import qa_bank,load_doc,Model,TAGS
from transport import inputs
from split import dense_gates
ROOT=Path(os.environ['ROOT'])
BASE=ROOT/'rep-r2'
FOLDER=ROOT/os.environ.get('RR_LABEL','cpu_replay1')
B='qkvo'
def collect():
    out=FOLDER
    out.mkdir()
    t=time.monotonic()
    m=Model('k',device='cpu')
    data=inputs(qa_bank(ROOT))
    native_check=m.verify(load_doc(ROOT,'sae_dev',2)[0])
    meta={}
    for subset in ('write','alt','high'):
        records=data[subset]
        plan=[]
        for p in range(0,len(records),8):
            ex=records[p:p+8]
            batch=m.qa(ex)
            capture={}
            def get(tag):
                def hook(layer,inp,y):
                    capture[tag]=[inp[0].detach(),y.requires_grad_(True)]
                return hook
            hooks=[getattr(m.att,k+'_proj').register_forward_hook(get(k))for k in B]
            try:ce=m.loss(batch)[0]
            finally:
                for h in hooks:h.remove()
            assert torch.equal(capture['q'][0],capture['v'][0]) and torch.equal(capture['q'][0],capture['k'][0])
            grads=torch.autograd.grad(ce.sum(),[capture[k][1] for k in B])
            assert all(float(g[~batch['valid']].abs().max())==0 if (~batch['valid']).any()else True for g in grads)
            y=dict(ce=ce.detach(),x=capture['q'][0],c=capture['o'][0],valid=batch['valid'],**dict(zip(B,grads)))
            save_state(out/f'{subset}_{p:03}.pt',y)
            plan.extend([dict(stratum=z['stratum'],group=z['group'],fact=z['fact']) for z in ex])
            print(subset,p,round(float(ce.detach().mean()),4),'seconds',round(time.monotonic()-t,2))
        meta[subset]=plan
    write_json(out/'facts.json',meta)
    write_json(out/'collected.json',dict(native=native_check,seconds=time.monotonic()-t,device='cpu',threads=torch.get_num_threads(),dtype='float32'))
if __name__=='__main__':collect()
