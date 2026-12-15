"""A two-example technical check only, outside the measurement groups for solver dev."""
import os
from pathlib import Path
from steps import *
import attention_inputs
attention_inputs.hide_unavailable_extensions()
root=Path(os.environ['ROOT'])
src,rec=corpus(qa_bank(root))
ix=draw(src['high'],121501)
assert ix.shape==(80,R,8)
m=Model('v',device='cpu')
_,gate=m.initial(False,expert=False)
upair=load_bases(root/'rep-r2'/'basis_v.pt','cpu')['F']
rows=src['high'][-8:]
z=m.qa(rows)
sample=torch.Generator().manual_seed(309)
w=torch.randn(2,R,4,m.W.shape[0],8,generator=sample)*.008
verify(m,z,gate,w,upair[1])
for a in ARMS:
    v=factor(w,a)
    if a=='aligned':
        assert torch.allclose(factor(w,'shared').flatten(2).norm(dim=2),v.flatten(2).norm(dim=2))
    y=edited(m,upair[1],gate,v.flatten(0,1),z,.0016)
    assert y.shape==(8,)and y.isfinite().all()
print('R5 solver checks passed')
