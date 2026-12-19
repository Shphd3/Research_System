"""Cache FP64 SVDs for reuse. A provisional cache is always verified before use."""
from inputs import MODEL, ROOT, WEIGHT_SHA, sha
from pathlib import Path
import json, hashlib, time, sys
import torch
import numpy as np

CACHE=ROOT/'factors'
def signature(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

def decompose(w,dest):
    assert w.shape==(2048,2048) and w.dtype==torch.bfloat16
    u,s,v=torch.linalg.svd(w.double(),full_matrices=False)
    err=((u*s)@v-w.double()).abs().max().item()
    assert err<1e-9
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez(f,u=(u*s).numpy(),v=v.numpy(),s=s.numpy(),err=err,sha=signature(w))
    dest.with_suffix('.tmp').replace(dest)

def main(partial=False):
    CACHE.mkdir(exist_ok=True)
    full=MODEL/'model.safetensors'
    if not partial:assert sha(full)==WEIGHT_SHA
    with (full if full.is_file() else full.with_suffix('.safetensors.part')).open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        header=json.loads(f.read(n))
        keys=sorted((name for name in header if name.endswith('_proj.weight') and
                     '.self_attn.' in name), key=lambda name:header[name]['data_offsets'])
        assert len(keys)==96
        for i,name in enumerate(keys):
            info=header[name]
            assert info['dtype']=='BF16' and info['shape']==[2048,2048]
            lo,hi=info['data_offsets']
            tag=name.split('.')[2]+'_'+name.split('.')[-2][0].upper()
            dest=CACHE/(tag+'.npz')
            if partial and dest.is_file():continue
            while True:
                f.seek(8+n+lo)
                raw=bytearray(f.read(hi-lo))
                if len(raw)==hi-lo and all(any(raw[j:j+2048]) for j in range(0,len(raw),65536)):break
                if not partial or full.exists():raise ValueError(name)
                time.sleep(3)
            w=torch.frombuffer(raw,dtype=torch.bfloat16).reshape(2048,2048)
            if dest.exists():
                with np.load(dest) as c:assert c['sha'].item()==signature(w)
            else:decompose(w,dest)
            print(i+1,tag,time.strftime('%T'),flush=True)
if __name__=='__main__':main('--provisional' in sys.argv)
