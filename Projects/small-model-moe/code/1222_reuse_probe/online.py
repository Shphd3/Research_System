"""Matched online evaluations, cut at 15,000 before primary analysis."""
import json
from recheck import *
def val(folder,arm):
 rows={}
 for path in sorted((O.parent/folder/'d384'/('run_'+arm)/arm).glob('*.jsonl')):
  for line in path.open('rb'):
   if b'"eval"' not in line:continue
   row=json.loads(line.strip(b'\0'))
   if row['event']=='eval'and row['step']<=15000:
    i=int(row['step'])
    assert row['eval_targets']==1024*1023 and row['tokens_seen']==130944*i
    assert abs(np.average(row['buckets'],weights=row['bucket_targets'])-row['loss'])<1e-6
    assert i not in rows or abs(rows[i]['loss']-row['loss'])<1e-7
    rows[i]=row
 assert sorted(rows)==[250]+list(range(500,15001,500))
 return rows
A=val('1220_pair','base');B=val('1222_v7reuse','reuse')
table=[]
for i in sorted(A):
 assert A[i]['bucket_targets']==B[i]['bucket_targets']
 for j,k in enumerate(['H','50-80','80-95','T','99-100','all']):
  x,y=[r[i]['buckets'][j] if j<5 else r[i]['loss'] for r in (A,B)]
  t=A[i]['bucket_targets'][j]if j<5 else A[i]['eval_targets']
  table.append(dict(step=i,training_targets=i*130944,group=k,targets=t,base=x,reuse=y,delta=y-x,contribution=(y-x)*t/A[i]['eval_targets']))
save('online_to_15000.csv',table)
for group in ['H','T','99-100','all']:
 a=[r['delta']for r in table if int(r['step'])>=6000 and r['group']==group]
 print(group,'negative',sum(x<0 for x in a),'of',len(a),'mean',np.mean(a),'last',a[-1])
