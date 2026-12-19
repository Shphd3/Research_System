"""Training/evaluation adapters. Training batches have tokens and NLL targets only."""
from universal import *
import torch
import torch.nn.functional as F

def order(c,rec):
    pre=c['task_config'].get('foundation',2)
    common=c.get('epochs',1)
    assert pre>0 and common>0
    rng=np.random.default_rng([rec['seed'],1115])
    def phase(n,k):
        return np.concatenate([np.arange(n)]+[rng.permutation(n) for _ in range(k-1)])
    return phase(rec['pre'],pre),phase(rec['common'],common)

def book_arrays(c,root,rec):
    assert sha(root/'arrays.npz')==rec['files']['arrays.npz']
    a,b=order(c,rec)
    dose=c['dose']
    with np.load(root/'arrays.npz') as pack:
        x,y=[np.concatenate([pack['pre_'+s][a],pack[dose+'_'+s][b],pack['after_'+s]]) for s in ('x','y')]
        rare=np.concatenate([np.zeros(len(a)+len(b),dtype=int),pack['rare_count']])
        tests={k:(pack[k+'_x'],pack[k+'_y']) for k in ('old','parent','tail')}
        # 'post' is the identity of the base exposure schedule before optional rehearsal.
        # 'stream' hashes every actual question and label, including changed replay.
        post=digest(pack['after_x'],pack['after_y'])
        if c.get('refresh'):
            from rehearse import apply
            apply(c['refresh'],c,pack,x,y,len(a)+len(b))
    return x,y,rare,tests,post,len(a),len(a)+len(b)

def tasks(c,root,rec):
    if rec['kind']!='books':
        from real_data import tasks as other
        return other(c,root,rec)
    x,y,rare,tests,post,first,warm=book_arrays(c,root,rec)
    assert x.shape==(len(y),rec['span']) and y.max()<rec['vocab'] and x.max()<rec['vocab']
    b=c['batch'];n=len(y)//b
    assert max(first%b,warm%b,len(y)%b,rec['joint']%b)==0
    assert rare.sum()==1024 and rare[:warm].sum()==0 and rare[warm+rec['joint']:].sum()==0
    def asdev(t):return torch.as_tensor(t.astype('i8'),device='cuda')
    tests={k:tuple(asdev(t) for t in z) for k,z in tests.items()}
    tests['curve']=tuple(t[:512] for t in tests['old'])
    return dict(x=asdev(x).reshape(n,b,-1),y=asdev(y).reshape(n,b),counts=np.full(n,b,int),
                stream=digest(x,y),post=post,tail_count=np.cumsum(rare.reshape(n,b).sum(1)),
                tests=tests,base=first//b,warm=warm//b,joint=(warm+rec['joint'])//b,steps=n)

def schedule(c,d):
    if c['task']!='books':
        from real_data import schedule as other
        return other(c,d)
    first,a,b,n=[d[k] for k in ('base','warm','joint','steps')]
    assert (b-a)%8==0
    marks={first,a,b,n}
    tests={i:('tail',) for i in range(a,b+1,(b-a)//8)}
    for i in [first//2,first]:tests[i]=('old',)
    for i in [first+(a-first)//2,a,b,n]:tests[i]=('tail','old','parent')
    return marks,tests

def evaluate(m,d,key,c,short=False):
    if c['task']!='books':
        from real_data import evaluate as other
        return other(m,d,key,c,short)
    # Score the same full panels at each time. Per-policy scoring only after the run.
    from engine import evalset
    return evalset(m,d,key,dict(c,task='lookup'),False)

