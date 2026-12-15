"""Build a replayable demonstration using only the synthetic S3 checkpoint."""
from pathlib import Path
import torch
import numpy as np
import shutil,sys,json
from register import REPO,ROOT
import pandas as pd
from demo import execute
from world import World
src=Path(__file__).parent
dest=REPO/'daily_research_reports/1215/attention/demo'
dest.mkdir(exist_ok=True)
for name in ['demo','tiny','world','split','packed']:
    shutil.copyfile(src/(name+'.py'),dest/(name+'.py'))
p=ROOT/'modtest-r6/seed14101/value_0.001_0.001'
sd=torch.load(p/'final.pt',map_location='cpu',weights_only=True)['model']
np.savez_compressed(dest/'model.npz',**{k:v.detach().cpu().numpy()for k,v in sd.items()})
z=execute(dest)
w=World(14101,'cpu')
raw=pd.read_csv(ROOT/'reviews/gain_s3_raw.csv')
whole=pd.read_csv(ROOT/'reviews/where_s3_raw.csv')
for name,mode,k in [('plain1','fixed',1),('plain2','fixed',2),('local1','history',1),('local2','history',2),('whole','whole',2)]:
    r=raw.query("seed==14101 and arm=='value' and tune==@mode and k==@k") if name!='whole'else whole.query("seed==14101 and arm=='value' and scale_target=='whole'")
    assert len(r)==1
    row=r.iloc[0]
    if name in z['scales']:assert row.factor==z['scales'][name]
    prob=np.array([a['by'][name][0] for a in z['examples']]).reshape(192,4)[w.rare]
    assert abs(row['tail']+np.log(prob[:,:3]).mean())<.0001
    assert abs(row['unseen']+np.log(prob[:,3]).mean())<.0001
print('calibrated',z['scales'],z['errors'])
q=pd.read_csv(ROOT/'reviews/memory_s3_cells.csv').query("seed==14101 & arm=='value' & method=='cal1'")
chosen=[]
for ex in z['examples']:
    h=q[q.cell==ex['cell']]
    ex['mixed_hit']=int(round(3*h.iloc[0].after_mix)) if len(h) else None
    ex['later_hit']=int(round(3*h.iloc[0].after_replay)) if len(h) else None
    if ex['form']==3 and ex['mixed_hit']==3 and ex['later_hit']==0 and not ex['calibration'] and ex['by']['plain2'][1]!=ex['answer'] and ex['by']['local1'][1]==ex['answer']:chosen.append(ex['cell'])
print('chosen',chosen)
z['chosen']=80 if 80 in chosen else chosen[0]
print(z['examples'][4*z['chosen']+3])
(ROOT/'reviews/replay.json').write_text(json.dumps(z,indent=1)+'\n')
