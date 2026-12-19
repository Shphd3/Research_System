"""Supplemental uniform grid after first discovery panel. Reuse the same forward code."""
import loop
import numpy as np
import torch
mainbank=loop.weightbank
def more_bank(net,d):
    out,meta=mainbank(net,d)
    for b in 'QKVO':
        W=getattr(net.layer,'w_'+b.lower()).weight
        u,s,vh=np.linalg.svd(W.cpu().numpy().astype(float),full_matrices=False)
        for k in [16,32,64,96,192,320,448]:
            out[b,str(k)]=torch.tensor((u[:,:k]*s[:k])@vh[:k],device='cuda',dtype=torch.float32)
            meta[b][str(k)]=[k,float(np.sum(s[:k]**2)/(s@s))]
    return out,meta
loop.weightbank=more_bank
def extra(d,mode):
    steps=[1,d] if d>1 else [1]
    if mode=='extra':
        return [(t,b,str(k),'cut')for t in steps for b in 'QKVO' for k in [16,32,64,96,192,320,448,576,704]]
    if mode=='c95':
        return [(t,b,'e95',v)for t in steps for b in 'QKVO' for v in ['scale']+['rand'+str(i) for i in range(8)]]
    raise ValueError(mode)
loop.conditions=extra
loop.main()
