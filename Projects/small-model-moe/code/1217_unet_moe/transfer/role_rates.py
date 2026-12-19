"""Scale actual AdamW parameter displacement, including decay, using disjoint parameter roles."""
import torch

def split(code):
    return code.split('__',1) if '__' in code else (code,'normal')

def groups(policy):
    m={'normal':(), 'gate':('names','router'), 'tail':('late',), 'both':('late','names','router'),
       'all':('late','early','names','router','readout'), 'id':('names',)}
    return m[policy]

def selected(module,key):
    _,policy=split(key)
    allowed=groups(policy)
    for k,p in module.named_parameters():
        if k in ('bank.w1','bank.w2'):
            if 'early' in allowed:yield p[:4]
            if 'late' in allowed:yield p[4:]
        else:
            role='names' if k=='words.weight' else ('router' if k.startswith('bank.') else 'readout')
            if role in allowed:yield p

def adapt_step(step):
    def perform(model,opt,x,name,y,rate,coef):
        views=list(selected(model,model.arm_name))
        old=[v.detach().clone() for v in views]
        result=step(model,opt,x,name,y,rate,coef)
        with torch.no_grad():
            for p,base in zip(views,old,strict=True):
                p.add_(p-base,alpha=3.)
        return result
    return perform

def rate_spec(k):
    _,strategy=split(k)
    return dict(including_decay=True,scale=4.,role=list(groups(strategy)),algorithm='FP32 AdamW displacement times four after shared clipping. Optimizer moments are unscaled.')

