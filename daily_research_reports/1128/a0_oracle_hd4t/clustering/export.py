"""Export the two released teacher maps to readable CSV and check them against receipts."""
from pathlib import Path
import numpy as np
import csv,json,hashlib,torch
p=Path(__file__).resolve().parent
rows=[]
for model,stem,meta in [('HD4-T','e16_tree.pt','e16_tree_manifest.json'),('Qwen-HD4-Oracle','teacher_map.npz','map_audit.json')]:
 m=json.loads((p/meta).read_text()); f=p/stem
 assert hashlib.sha256(f.read_bytes()).hexdigest()==m['sha256']
 if model=='HD4-T':
  z=torch.load(f,map_location='cpu',weights_only=True);counts=m['heldout']['levels'][-1]['counts']
 else:
  z=np.load(f);counts=m['levels'][-1]
 leaf=np.asarray(z['leaf']);w=np.asarray(z['weight'])
 assert set(leaf)==set(range(16)) and np.isfinite(w).all()
 with (p/(model+'_feature_membership.csv')).open('w') as fp:
  wr=csv.writer(fp);wr.writerow(['feature_id','leaf_id','path_bits','idf_weight'])
  wr.writerows((i,int(l),f'{l:04b}',float(w[i])) for i,l in enumerate(leaf))
 n=np.bincount(leaf)
 if 'feature_counts' in m:np.testing.assert_array_equal(n,m['feature_counts'])
 for i,(a,b) in enumerate(zip(n,counts)):rows.append([model,i,f'{i:04b}',a,b,b/sum(counts)])
with (p/'leaf_summary.csv').open('w') as fp:
 wr=csv.writer(fp);wr.writerow(['teacher','leaf_id','path_bits','dictionary_features','heldout_positions','heldout_share']);wr.writerows(rows)
