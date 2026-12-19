"""Direct E15 (legacy item order and matched test split), plus later data protocols."""
from universal import *
import torch

def other(c,root,rec):
    if rec['kind']!='e15':
        from transfer_data import tasks
        return tasks(c,root,rec)
    assert sha(root/'arrays.npz')==rec['files']['arrays.npz']
    b=c['batch'];e=c['epochs'];w=rec['seed']
    asdev=lambda a:torch.as_tensor(a.astype('i8'),device='cuda')
    with np.load(root/'arrays.npz') as data:
        ids=np.concatenate([np.arange(65536),*[np.random.default_rng([w,637,j]).permutation(65536) for j in range(1,e)]])
        stream=digest(data['train_x'],data['train_y'],ids)
        z=asdev(ids)
        x=asdev(data['train_x'])[z].reshape(-1,b,45)
        y=asdev(data['train_y'])[z].reshape(-1,b)
        rare=np.cumsum(data['rare_count'][ids].reshape(-1,b).sum(1))
        tests={k:tuple(asdev(data[k+'_'+j]) for j in ('x','y')) for k in ('tail','old')}
    tests['curve']=tuple(v[:512] for v in tests['tail'])
    return dict(x=x,y=y,tests=tests,steps=len(x),counts=np.full(len(x),b,int),tail_count=rare,
                stream=stream,post=rec['input_sha'],warm=1024,joint=len(x))

def points(c,d):
    if c['task']!='e15':
        from transfer_data import schedule
        return schedule(c,d)
    n=d['steps']
    marks=set(i for i in [1024,4096,n] if i<=n)
    return marks,{i:('tail','old') for i in range(512,n+1,512)}

def evaluate(m,d,key,c,short=False):
    if c['task']!='e15':
        from transfer_data import evaluate as measure
        return measure(m,d,key,c,short)
    from engine import evalset
    return evalset(m,d,key,dict(c,task='lookup'),short)
