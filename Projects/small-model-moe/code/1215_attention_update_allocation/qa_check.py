"""Bounded CPU dry path with synthetic magnitudes, development-only inputs and identities."""
from real import *
import attention_inputs
attention_inputs.hide_unavailable_extensions()
root=Path(os.environ['ROOT'])
d=qa_bank(root)
m=Model('o',device='cpu')
x,g=m.initial()
t=load_doc(root,'sae_dev',6)[0]
U,S,V=basis(m.W)
ds,ac=[],[]
for two in np.array_split(t,3):
    l,aux=m.loss(m.data(two),x,g,grab=True)
    gw,ge=torch.autograd.grad(l.mean(),x)
    ds.append(dirder(gw,U,V))
    ac.append(aux['x']@V)
idx,_,_=library(S,torch.cat(ac),torch.stack(ds))
print('library',len(idx),flush=True)
u,v=sub(U,V,idx['T'])
rows=query_rows(d,'common_fit',20,0)
b=m.qa(rows)
result=qa_arm(m,[b]*5,{'same':b},u,v,'learn')
print('same probability identity',result['after']['same']['margin']==result['finish']['same']['margin'])
print('ok',result['steps'][-1]['relative'])
