"""Post hoc scale checks with saved vectors. No access to model activations beyond the archive."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

def center(x):
    return x-x.mean(1,keepdim=True)

def cka(x):
    x=center(x)
    g=F.normalize((x@x.mT).flatten(1),dim=1)
    return (g@g.T).cpu().numpy()

@torch.inference_mode()
def main(root):
    full=root/'full'
    dst=root/'analysis'
    dst.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False
    docs=[json.loads(r) for r in (root/'inputs/natural.jsonl').read_text().splitlines()]
    model=Path(json.loads((full/'receipt.json').read_text())['model'])
    tok=Tokenizer.from_file(str(model/'tokenizer.json'))
    x=torch.as_tensor(np.load(full/'positions_V.npy'),dtype=torch.float32,device='cuda').flatten(1,2)
    assert x.shape==(28,3072,1024)
    raw=cka(x)
    err=float(np.max(abs(raw-np.load(full/'cka.npz')['V_raw'])))
    assert err<1e-4,err
    norm=cka(F.normalize(center(x),dim=-1))
    energy=center(x).square().sum(-1)
    top=energy[12:15].sum(0).topk(round(.01*x.size(1))).indices
    keep=torch.ones(x.size(1),device='cuda',dtype=torch.bool)
    keep[top]=False
    trimmed=cka(x[:,keep])
    frac=(energy[:,top].sum(-1)/energy.sum(-1)).cpu().numpy()
    rows=[]
    for t in top.tolist():
        i,j=divmod(t,8)
        p=docs[i]['cka'][j]
        rows.append(dict(doc=i,slot=j,position=p,word=tok.decode([docs[i]['ids'][p]]),
                         contribution=(energy[12:15,t]/energy[12:15].sum(-1)).tolist()))
    np.savez(dst/'scale.npz',V_raw=raw,V_unit=norm,V_trim=trimmed,fraction=frac,removed=top.cpu().numpy())
    info=dict(max_abs_error=err,shared_trim_fraction=frac.tolist(),top=rows)
    (dst/'energy.json').write_text(json.dumps(info,indent=2))
    print('maximum error',err,'fraction L12-L15',frac[12:16], 'docs',len(set(t['doc'] for t in rows)))
    print('top',rows[:3])
    for x in (raw,norm,trimmed):
        print(x[12:16,12:16].round(4))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    main(a.parse_args().root)
