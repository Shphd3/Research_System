"""Re-tabulate the existing five K-overlap draws by subject. No model inference.
Run from the Research_System checkout with python -B physics.py."""
import os,sys,csv
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pyarrow.parquet as pq
here=Path(__file__).resolve().parent
root=here.parents[2]
O=Path('/data/250010109/MoE_Router/experiments/1223_k_overlap')
os.environ['KOUT']=str(O)
sys.path.insert(0,str(root/'Projects/small-model-moe/code/1223_k_overlap'))
from geometry import assignments,ov,principal,W
file,=Path('/data/share/109_cache_dir/hf_data/hub/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all').glob('test*.parquet')
ds=pq.read_table(file,columns=['subject']).column(0).to_pylist()
with (here.parent/'kv_overlap/data/geometry.csv').open() as f:
    old={(r['panel'],r['grouping'],r['metric'],int(r['early']),int(r['late'])):float(r['value']) for r in csv.DictReader(f) if r['kind']=='K' and r['T']=='20'}
data=[];checks=[];seen=set()
for tag,n in [('m32',32),('m24',16)]:
    rows=np.load(O.parent/'1222_stage_write'/f'{tag}.npz')['row']
    assert len(rows)==len(set(rows))==16*n and not seen.intersection(rows)
    seen.update(rows)
    idx=np.arange(len(rows)).reshape(16,-1,2).transpose(1,0,2).ravel()
    labels=np.array([ds[i] for i in rows[idx.argsort()]]).reshape(16,-1)
    assert np.all(labels==labels[:,0:1]) and labels[2,0]=='high_school_physics'
    assert len(set(labels[:,0]))==16
    p=np.arange(16);eq=p[:,None]==p;band=p[:,None]//4==p//4
    for rep in range(5):
        mode,ix=next(assignments(n,20,1223090+rep))
        assert mode=='subject'
        prev=None
        for i in W:
            ds0=np.load(O/f'{tag}_K{i}.npy',mmap_mode='r')[:,:,:20].transpose(0,2,1,3).reshape(-1,4,128)
            x=ds0[ix].transpose(0,2,1,3).astype('f8')
            u=principal(x.swapaxes(-1,-2)@x).reshape(16,-1,4,128,8)
            v=np.roll(u,-n//16,axis=1).transpose(1,0,2,3,4)[None]
            pair=ov(u[:,:,None],v).mean((1,3))
            row=dict(panel=tag,questions_per_subject=n,draw=rep,writer=i)
            for key,mask in [('subject',eq),('broad',band&~eq),('mixed',~band)]:
                row['physics_'+key]=float(pair[2,mask[2]].mean())
                row['all_'+key]=float(pair[mask].mean())
            if prev is not None:
                row['prior_writer']=j
                cross=ov(prev,u)
                row['same_bag_physics']=float(cross[2].mean())
                row['same_bag_all_subjects']=float(cross.mean())
                row['same_bag_mixed_reference_mean']=old[tag,'mixed','overlap_raw',j,i]
            data.append(row)
            prev=u;j=i
    for i in W:
        pick=[r for r in data if r['panel']==tag and r['writer']==i]
        for key in ['subject','broad','mixed']:
            checks.append(abs(np.mean([r['all_'+key] for r in pick])-old[tag,'subject','other_raw_'+key,i,i]))
        if i:
            checks.append(abs(np.mean([r['same_bag_all_subjects'] for r in pick])-old[tag,'subject','overlap_raw',pick[0]['prior_writer'],i]))
    for key in ['physics_subject','physics_broad','physics_mixed','all_subject','all_broad','all_mixed','same_bag_physics','same_bag_all_subjects','same_bag_mixed_reference_mean']:
        print(tag,key, [round(100*np.mean([r[key] for r in data if r['panel']==tag and r['writer']==i]),3) for i in W if i or not key.startswith('same_bag')],flush=True)
print('Aggregate checks',len(checks),max(checks))
assert max(checks)<1e-8
with (here/'physics_draws.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[-1]));w.writeheader();w.writerows(data)
