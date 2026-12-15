"""Forensic check of the failed N3 sparse replay; untouched model, no new optimizer steps."""
import torch,os,json,sys,numpy as np
from pathlib import Path
from native import pick_inputs,features,score
from qwen import Model
from split import dense_gates,delta
from fold import original
from attention_inputs import hide_unavailable_extensions
hide_unavailable_extensions()
root=Path(os.environ['ROOT'])
m=Model('o',device='cpu')
for arg in sys.argv[1:]:
    loc=root/arg
    f=torch.load(loc/'final.pt',map_location='cpu',weights_only=True)
    assert f['step']==256
    _,_,val,_=pick_inputs(root,f['rank'],False)
    test=m.data(val[:8])
    state=f['state']
    route=state['gate']
    assert all(torch.isfinite(v).all()for v in state.values())
    assert f['config']['source']=='prefix'
    inputs=features(m,test)
    s=score(inputs,inputs,route,'prefix')
    p=dense_gates(s)
    a,b=s.topk(2,dim=-1).values.unbind(-1)
    gap=(a-b)
    stats=dict(positions=len(p.flatten(0,1)),maxgap=float(gap.max()),zeros=int(((p>0).sum(-1)==1).sum()),
         max_sum_distance=float((p.sum(-1)-1).abs().max()),finite=bool(torch.isfinite(s).all()),
         p_min_positive=float(p[p>0].min()),gap_trigger=float(gap[(p>0).sum(-1)==1].min())if ((p>0).sum(-1)==1).any()else None)
    x=torch.randn(8,64,8,generator=torch.Generator().manual_seed(3))
    D=state['B']
    stats['err']=float((original(x,p,D)-delta(x,D,p)).abs().max())
    print(arg,stats,flush=True)
