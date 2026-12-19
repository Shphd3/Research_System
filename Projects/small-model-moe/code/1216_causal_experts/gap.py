"""Frozen diagnostic of candidate identity and strength at the depot task."""
from util import *
from measure import datasets
from transfer import create
import torch

@torch.no_grad()
def diag(p,split='dev'):
    c=torch.load(p,map_location='cpu',weights_only=False)
    m=create(**c['config']['arch'])
    m.load_state_dict(c['model'])
    m.cuda().eval();m.trusted_inputs=True
    data,_,meta=datasets(c['config']['data'],split,'cuda')
    og=[];joint=[]
    for sequences,labels in zip(data.split(128),meta.split(128)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw,changed=m.outputs(sequences[:,:-1])
        key=(torch.arange(len(labels),device='cuda'),labels[:,1]-1)
        og.append(raw[key]);joint.append(changed[key])
    A=torch.cat(og);Z=torch.cat(joint);D=Z-A
    ids=torch.arange(len(data),device='cuda')
    y=data[ids,meta[:,1]];color=meta[:,5]
    results={}
    for name,k in [('ordinary',0),('change',2),('hard',4)]:
        take=meta[:,0]==k
        prior_margin=A[ids,color]-A[ids,y]
        edit_margin=D[ids,y]-D[ids,color]
        r=dict(default_rate=float((A.argmax(-1)[take]==color[take]).float().mean()),
               avg_cost=float(prior_margin[take].mean()),avg_change=float(edit_margin[take].mean()),
               accuracy=[float(((D+A*w).argmax(-1)[take]==y[take]).float().mean()) for w in (0.,.25,.5,1.)])
        results[name]=r
    return results

if __name__=='__main__':
    out=ROOT/'d5_margin';out.mkdir()
    results={}
    for p in sorted((ROOT/'d5').glob('s*/final.pt')):
        r=diag(p);results[p.parent.name]=r
        print(p.parent.name,[(round(r[k]['avg_cost'],2),round(r[k]['avg_change'],2)) for k in ['change','hard']],
              [round(v,3) for v in r['hard']['accuracy']])
    shutil.copy(__file__,out/'gap.py')
    save(out/'margins.json',results)
    seal(out,dict(stage='d5',alpha=[0,.25,.5,1.]))
