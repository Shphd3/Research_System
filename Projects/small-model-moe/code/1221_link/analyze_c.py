import numpy as np,csv,sys
from pathlib import Path
from analyze_a import bootstrap
root,dest=map(Path,sys.argv[1:3])
z=[np.load(root/f'dclm{s}.npz') for s in range(1213,1216)]
assert all(np.array_equal(f['ids'],z[0]['ids']) and np.array_equal(f['names'],z[0]['names']) for f in z)
v=np.stack([f['nll'].astype(float).mean(-1) for f in z])
d=dict(zip(z[0]['names'],np.moveaxis(v,-1,0)))
w=bootstrap(256); pair=bootstrap(128)
stats={}
for k,val in d.items():
    r=k[:2];stats[k]=val-d[r+'_native']
    if k.endswith('_CS') or k.endswith('_soft') or k.endswith('_top') or k.endswith('_rawSoft'):
        base,method=k.rsplit('_',1)
        compare=dict(CS=['coarse','wrong','S','direct','directCS','CK','CV','shift','RC'],soft=['S','mis','rand','other_z','own','nearword','farword','otherK'],top=['S','miss','recent','selftop'],rawSoft=['rawS'])[method]
        for other in compare:
            key=(base if other!='coarse' else r)+'_'+other
            if key in d:stats[base+'_'+other+'-'+method]=d[key]-val
arr=np.stack(list(stats.values()),-1)
avg=arr.mean(0)
lo,hi=np.quantile(w@avg,[.025,.975],axis=0)
plo,phi=np.quantile(pair@avg.reshape(128,2,-1).mean(1),[.025,.975],axis=0)
with (dest/'dclm_effects.csv').open('w') as out:
    wr=csv.writer(out);wr.writerow(['contrast','mean','lo','hi','pair_lo','pair_hi','1213','1214','1215'])
    for i,name in enumerate(stats):
        rec=[name,avg[:,i].mean(),lo[i],hi[i],plo[i],phi[i],*arr[:,:,i].mean(1)]
        wr.writerow(rec)
        if name in ['R2_coarse','R3_coarse','R4_coarse','R5_coarse','R6_coarse'] or name.startswith(('R4_3_','R6_5_','R6_1_')) and name.split('_')[-1] in ['S','CS','S-CS','wrong-CS','direct','directCS','rawS-rawSoft','S-soft','mis-soft','otherK-soft','S-top','recent-top','CK-CS','CV-CS','shift-CS']:
            print(name,*(round(x*1000,3) for x in rec[1:4]+rec[6:]))
print('native',v[:,:,0].mean((0,1)), 'position wins',np.bincount(np.stack([t['wins'] for t in z]).ravel())/np.stack([t['wins'] for t in z]).size)
