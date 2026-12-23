from prepare import web,tok,digest
from sources import readset
from tasks import enc,labels
from pathlib import Path
import csv, numpy as np, os,json,re,itertools,collections
L=Path(os.environ['ZE']);W=Path(os.environ['XW']);E=Path(os.environ['XE'])
data=np.load(W/'pages.npy')
ids=list(csv.DictReader(open(E/'pages.csv')))
seq={int(v['row']):j for j,v in enumerate(ids)}
assert len(seq)==len(data)==512
ct=0;dups=[]
for i,s in web(269):
    if i not in seq:continue
    j=seq[i];ts=tok.encode(s[:1802],add_special_tokens=False).ids[:129]
    assert len(ts)==129 and list(data[j])==ts and digest(ts)==ids[j]['prefix']
    assert ts[97:129]==list(data[j,-32:])
    ct+=1
    if ct==512:break
assert ct==512
print('DCLM 269 exact row matches, incl. 32 next-token labels',ct,ct*129,'scored',ct*32)
print('wording audit: count of literal label occurrences among test stems')
rr=[x for x in readset('questions') if x['fold']=='hold']
norm=lambda a:re.sub(r'[^a-z]','',a.lower())
assert len(set(norm(x['stem']) for x in rr))==512
print([sum(any(re.search(r'\b'+re.escape(p)+r'\b',v['stem'].lower()) for p in labels(v['leaf'],g)) for v in rr) for g in range(3)])
fit=[v for v in map(json.loads,open(E/'items.jsonl')) if v['split']=='base']
print('fit unique normalized (remove digits)',len(set(norm(x['text']) for x in fit)))
print('test unique normalized (remove digits)',len(set(norm(x['stem']) for x in rr)))
print('fit/test normalized intersection',len(set(norm(x['text']) for x in fit)&set(norm(x['stem']) for x in rr)))
for t in range(8):
    z=[v for v in rr if v['leaf']==t]
    assert len(z)==64
    print(t,labels(t,2),z[0]['fam'],z[0]['stem'],z[1]['stem'])
