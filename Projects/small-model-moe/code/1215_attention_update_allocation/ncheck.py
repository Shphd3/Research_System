"""Engineering qualification only. Reuses dev documents to check updates and resume."""
from ntp import *
import attention_inputs
attention_inputs.hide_unavailable_extensions()
root=Path(os.environ['ROOT'])
m=Model('o',device='cpu')
from split import basis,sub
U,s,V=basis(m.W)
dirs={'S':sub(U,V,np.arange(8))}
sample=m.data(load_doc(root,'sae_dev',4*BATCH,offset=2052)[0])
val=portion(sample,0,BATCH)
mask={'all':torch.ones_like(val['y'],dtype=torch.bool)}
for k in ('split','learned','center'):
    p=root/os.environ['DRY_PATH']/k
    r=run(m,dirs,sample,val,None,mask,(k,'S','learn' if k=='split'else 'plain',.03 if k=='split'else 1e-5),p,0,True)
    print(k,check_events(p,4,4*INC),r['train_s'])
