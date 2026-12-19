"""Audit paired public paths at initialization, archived steps and in a frozen autograd graph."""
from util import *
import torch
from transfer import create
from confirm import restore
def isolated(stage,seed,names):
    t=ROOT/'remote'/stage/'results'
    out=ROOT/(stage+'_isolation')
    out.mkdir()
    shutil.copy(HERE/'isolation.py',out)
    dev=torch.tensor(np.load(ROOT/'text/dev.npy')[:32].astype(np.int64),device='cuda')
    x,y=dev[:,:-1],dev[:,1:]
    rows={}
    reference={}
    for a in names:
        run='s'+str(seed)+'_'+a
        path=t/'train'/run
        cfg=json.load(open(path/'config.json'))
        assert cfg['seed']==seed
        torch.manual_seed(seed)
        arch=create(**cfg['arch'])
        rec={}
        for k in ('init','resume','smoke','train'):
            key='smoke' if k=='resume' else k
            mp=t/key/run/('resume.pt' if k=='resume' else 'final.pt')
            if k=='init':sd=arch.state_dict()
            else:
                manifest=json.load(open(t/key/'manifest.json'))['files']
                assert sha(mp)==manifest[run+'/'+mp.name]
                sd=torch.load(mp,map_location='cpu',weights_only=False)['model']
            state={name:v for name,v in sd.items() if not name.startswith('editor.')}
            if k not in reference:reference[k]=state
            change={n:float((p-reference[k][n]).abs().max()) for n,p in state.items()}
            rec[k]=dict(max_abs=max(change.values()),nchanged=sum(v!=0 for v in change.values()))
            if k=='init':assert rec[k]['nchanged']==0
        if arch.editors:
            model=restore(path)
            groups=[[],[]]
            for n,p in model.named_parameters():groups[int(n.startswith('editor.'))].append(p)
            # Watch each objective separately, also for the learned-strength variant.
            with torch.autocast('cuda',dtype=torch.bfloat16):
                final,base=model.components(x,y)
            for loss,label,owned in ((final,'editor',1),(base,'public',0)):
                grads=torch.autograd.grad(loss.mean(),groups[1-owned]+groups[owned],allow_unused=True,retain_graph=owned==1)
                cross=grads[:len(groups[1-owned])]
                own=grads[len(cross):]
                assert all(v is None for v in cross)
                assert all(v is not None and torch.isfinite(v).all() for v in own)
                rec[label]=dict(cross_connected=sum(v is not None for v in cross),other_params=len(cross),
                                  gradient_norm=float(torch.stack([v.norm() for v in own]).norm()))
            del model
        rows[a]=rec
        print(a,rec)
    save(out/'audit.json',rows)
    seal(out,dict(seed=seed,stage=stage))
if __name__=='__main__':
    isolated('r9',2718,['hybrid_0_16_p60_always_gridpast1']+['hybrid_4_16_p60_'+k+'_gridpast1' for k in ('always','learn','prob')])

