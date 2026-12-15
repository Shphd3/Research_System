"""The raw LM loss is also the entire objective. No expert loss or load regularizer."""
import os,time,json,shutil,tempfile,hashlib
from pathlib import Path
import numpy as np
import torch

def write_json(p,obj):
    t=p.with_suffix(p.suffix+'.partial')
    t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    t.replace(p)
def save_state(p,obj):
    t=p.with_suffix('.partial')
    torch.save(obj,t)
    t.replace(p)
class Events:
    def __init__(self,root):
        from torch.utils.tensorboard import SummaryWriter
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix='a12_tb_')
        self.tb=SummaryWriter(log_dir=self.temp.name,flush_secs=15)
        self.prev=0
    def log(self,step,tokens,increment,loss,lr,extra=None):
        assert tokens>self.prev and np.isfinite(loss) and tokens>=increment
        self.prev=tokens
        for tag,val in [('tokens/train_lm_loss',loss),('tokens/train_total_loss',loss),('progress/optimizer_step',step)]:
            self.tb.add_scalar(tag,val,tokens)
        for tag,val in [('updates/train_lm_loss',loss),('updates/learning_rate',lr),('progress/tokens_seen',tokens),('progress/effective_tokens_per_update',increment)]:
            self.tb.add_scalar(tag,val,step)
        if extra:
            for tag,val in extra.items():self.tb.add_scalar('updates/'+tag,val,step)
    def close(self):
        self.tb.close()
        final=self.root/'tensorboard'
        final.mkdir(exist_ok=True)
        for p in Path(self.temp.name).glob('events*'):
            shutil.copyfile(p,final/p.name)
        self.temp.cleanup()
        assert len(list(final.glob('events*')))>0
def check_events(root,steps,budget):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    e=EventAccumulator(str(Path(root)/'tensorboard')).Reload()
    needed=['tokens/train_lm_loss','tokens/train_total_loss','progress/optimizer_step','updates/train_lm_loss',
            'updates/learning_rate','progress/tokens_seen','progress/effective_tokens_per_update']
    for tag in needed:
        arr=e.Scalars(tag)
        assert len(arr)>0 and np.isfinite([x.value for x in arr]).all()
        assert np.all(np.diff([x.step for x in arr])>0)
        assert arr[-1].step==(budget if tag.startswith('tokens/') or tag=='progress/optimizer_step' else steps)
    return dict(tags=needed,count=len(arr),last_token=budget,last_step=steps)
def store_rng(device):
    return torch.get_rng_state(),torch.cuda.get_rng_state()if device=='cuda' else None
def load_rng(state):
    torch.set_rng_state(state[0].cpu())
    if state[1] is not None:torch.cuda.set_rng_state(state[1].cpu())
