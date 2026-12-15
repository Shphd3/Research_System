"""Fixed-document cache geometry, learned Q/O subspaces and actual evidence spans."""
import itertools
from math import acos, degrees

import numpy as np
import torch

from micro_model import QO_ARMS,RANK

def geometry(a,side='right',center=False):
    a=np.asarray(a,dtype=np.float32)
    if center:a=a-a.mean(0,keepdims=True)
    gram=a.T@a if side=='right' else a@a.T
    eig,b=np.linalg.eigh(gram)
    eig=np.maximum(eig[::-1].copy(),0.)
    b=b[:,::-1].copy()
    p=eig/max(float(eig.sum()),1e-30)
    s=np.sqrt(eig);q=s/max(float(s.sum()),1e-30)
    def entropy_rank(z):
        nz=z[z>1e-11]
        return float(np.exp(-(nz*np.log(nz)).sum()))
    m=dict(top1=float(p[0]),erank_energy=entropy_rank(p),erank_sv=entropy_rank(q),
           top8=float(p[:8].sum()),full_energy=float(eig.sum()))
    return m,b[:,:16]

def overlap(a,b,k):
    return float(np.square(a[:,:k].T@b[:,:k]).sum()/k)

def average_overlap(bases,k=16):
    pairs=[overlap(a,b,k) for a,b in itertools.combinations(bases,2)]
    return float(np.mean(pairs)) if pairs else np.nan

def array(t):
    return t.detach().float().cpu().numpy()

class Spectra:
    def __init__(self):
        self.previous={};self.first={}
    def record(self,model,batch,step,budget,routes):
        ids,lens,fam=batch['ids'],batch['lens'],batch['family']
        with torch.no_grad(),torch.autocast(ids.device.type,dtype=torch.bfloat16,enabled=ids.is_cuda):
            _,_,_,_,caches,reads=model(ids,lens,fam,step,budget,override=routes,inspect=True)
        cache_rows=[];weight_rows=[];leaf_rows=[];cross_rows=[];read_rows=[]
        for l,(k,v) in caches.items():
            for op,mat in [('K',k),('V',v)]:
                all_docs=array(mat.transpose(1,2).flatten(2));range_docs=np.unique(fam.cpu().numpy(),return_index=True)[1] if l==5 else range(1)
                for j in range_docs:
                    a=all_docs[j,:int(lens[j])]
                    for centered in (False,True) if l==5 else (False,):
                        stats,vec=geometry(a[1:],center=centered)
                        key=(l,op,j,centered)
                        row=dict(step=step,layer=l,op=op,doc=int(batch['row_id'][j]),family=int(fam[j]),
                                 nonfirst_tokens=len(a)-1,centered=centered,**stats,
                                 pos0_energy=float((a[0]**2).sum()/max((a**2).sum(),1e-30)))
                        if key in self.previous:
                            before,old=self.previous[key];cos=abs(float(vec[:,0]@old[:,0]))
                            row.update(previous_step=before,cosine_previous=float(min(1,cos)),
                                       angle_previous=degrees(acos(max(0,min(1,cos)))),
                                       overlap8_previous=overlap(vec,old,8),overlap8_initial=overlap(vec,self.first[key],8))
                        else:self.first[key]=vec
                        self.previous[key]=(step,vec);cache_rows.append(row)
        directions={}
        for i,layer in enumerate(model.layers):
            for op,w in zip(('Q','O','K','V'),layer.operators()):
                if w is None:continue
                side='left' if op=='O' else 'right'
                stats,vec=geometry(array(w),side);directions[i,op]=vec
                weight_rows.append(dict(step=step,layer=i,op=op,side=side,**stats))
        for op in ('Q','O'):
            for a,b in itertools.combinations(range(5,10),2):
                cross_rows.append(dict(step=step,op=op,la=a,lb=b,overlap16=overlap(directions[a,op],directions[b,op],16),
                                       overlap8=overlap(directions[a,op],directions[b,op],8)))
        if model.arm in QO_ARMS:
            for i,layer in enumerate(model.layers[6:],6):
                for op,mats in [('Q',array(layer.leaf_q.down.transpose(1,2))),('O',array(layer.leaf_o.up))]:
                    # Right singular span of full rank Q leaf = columns of down.T,
                    # left singular span of full rank O leaf = columns of up.
                    bases=[np.linalg.qr(m,mode='reduced')[0] for m in mats]
                    for a,b in itertools.combinations(range(4),2):
                        leaf_rows.append(dict(step=step,layer=i,op=op,leaf_a=a,leaf_b=b,
                                              overlap16=overlap(bases[a],bases[b],RANK)))
        all_ids=array(ids).astype(int)
        evidence=batch['evidence'].cpu().numpy()
        choices=batch['choices'].cpu().numpy()
        for i,types in reads.items():
            for op,masses in types.items():
                mass=array(masses)
                for j,row in enumerate(mass):
                    pos1,pos2=evidence[j]
                    others=np.flatnonzero(np.isin(all_ids[j,:int(lens[j])],choices[j]))
                    others=others[others!=pos2]
                    read_rows.append(dict(step=step,layer=i,branch=op,doc=int(batch['row_id'][j]),family=int(fam[j]),
                                          hop1=float(row[pos1]),hop2=float(row[pos2]),pos0=float(row[0]),
                                          other_family_value=float(row[others].mean()) if len(others) else None,
                                          comparison_count=len(others),hop2_distance=int(lens[j])-1-pos2))
        return dict(cache=cache_rows,weights=weight_rows,across_layers=cross_rows,leaves=leaf_rows,evidence=read_rows)
