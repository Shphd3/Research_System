"""Rebuild the plotted tables from adjacent read-only project result tables."""
import csv,statistics, pathlib
here=pathlib.Path(__file__).resolve().parent
def get(src):return list(csv.DictReader((here.parent/src).open()))
def save(fn,rows):
 with (here/fn).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rows=[]
for folder in ['value_test','kv_policy']:
 for task in ['continuation','summary']:
  r=[a for a in get(folder+'/tables/boundary.csv') if a['task']==task and a['window']=='later' and a['metric']=='L' and a['head']=='all' and a['round']=='4']
  q,=[a for a in r if a['seed']=='pooled']
  assert len(r)==4 and abs(statistics.mean(float(a['mean']) for a in r if a!=q)-float(q['mean']))<1e-10
  rows.append(dict(source=folder,**q))
save('effects.csv',rows)
t=[a for a in get('loop/tables/train_eval.csv') if a['step']=='1024' and a['arm'] in ['v6','latest','full']]
assert len(t)==9
save('training.csv',t)
for a in ['v6','latest','full']:print(a,statistics.mean(float(x['nll']) for x in t if x['arm']==a))

