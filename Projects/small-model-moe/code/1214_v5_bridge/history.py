"""Direct reproduction from E01's original saved individual Gram matrix and head scores."""
import json,os,numpy as np
from pathlib import Path
from natural_stream import BASE,WORK,fcsv
old=BASE/'1210_common_tail_attention_overlap'
output=[]
for name,layer in [('a0_05b',7),('a0_19b',7),('a0_37b',7),('qwen06',19),('qwen8',24),('qwen8',28)]:
 d=old/'models'/name/f'L{layer}'
 z=np.load(d/'gradient_gram.npz');a=np.load(d/'a_per_query.npz')
 g=z['gram'];r=json.load(open(d/'kappa.json'));w=np.array(r['weights']);n=r['common_gradient_rows']
 v,h=np.linalg.eigh(g[:n,:n]);h=h[:,-8:];x=h.T@g[:n,-160:]/v[-8:,None]**.5
 u=(z['stratum'][-160:]==np.array(r['strata'])[:,None])/40
 denom=np.diag(u@g[-160:,-160:]@u.T);num=((u@x.T)**2).sum(1)
 full=np.diag(g)[-160:]
 k=w@num/(w@denom);e=w@(u@(x*x).sum(0))/(w@(u@full))
 assert abs(k-r['tail']['eval']['ranks']['8']['kappa'])<1e-10
 output.append(dict(model=name,layer=layer,kappa=k,projected=w@num,den=w@denom,event=e,A=a['a_r8'].mean(dtype=float),pos=(a['a_r8']>0).mean(),delta_nll=a['remove_common_delta_nll'].mean(),mass=a['full_mass'].mean()))
fcsv(WORK/'original_gram.csv',output)
print({key:np.mean([x[key] for x in output[:3]]) for key in ('kappa','event','A','pos')})
