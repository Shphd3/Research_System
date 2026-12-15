"""The retrieval objective has no LM tokens. One effective target is one complete code query."""
import numpy as np
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
TAGS=['targets/train_code_half_mse','updates/train_code_half_mse','targets/train_total_loss','updates/learning_rate',
      'progress/targets_seen','progress/optimizer_step','progress/effective_targets_per_update']
def code_events(root,values,lr,batch,start=0,label='main',extra=None):
    e=SummaryWriter(str(Path(root)/'tensorboard'/label),max_queue=10000)
    assert np.isfinite(values).all()
    for j,z in enumerate(values):
        t=j+start+1;n=batch*t
        for tag,v,x in zip(TAGS,(z,z,z,lr,n,t,batch),(n,t,n,t,t,n,t)):
            e.add_scalar(tag,float(v),int(x))
        for key,value in (extra or {}).items():e.add_scalar(key,float(value),t)
    e.close()
def code_check(root,label,n,batch):
    e=EventAccumulator(str(Path(root)/'tensorboard'/label),size_guidance={'scalars':0}).Reload()
    for tag in TAGS:
        v=e.Scalars(tag);assert v and all(np.isfinite(x.value) for x in v)
        assert v[-1].step==(n*batch if tag.startswith('targets/') or tag=='progress/optimizer_step' else n)
        assert all(x.step<y.step for x,y in zip(v,v[1:]))
    return True
