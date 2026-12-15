"""Held-out majority predictors with deliberately restricted information."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
ROOT = Path('/data/250010109/MoE_Router/experiments/1201_spectral_training')
def load(split):
    return [json.loads(s) for s in (ROOT/'data'/f'{split}.jsonl').open()]
def features(x):
    g=x['gold']
    return ((), (g['combo'],), (g['combo'],g['start']), (g['combo'],g['middle']), (g['family'],g['end']))
methods=['global majority','combination','combination and start','combination and first lookup','given correct endpoint and rule']
train, test=load('train'),load('test')
table=[defaultdict(Counter) for _ in methods]
for ex in train:
    for bank,key in zip(table,features(ex)):
        bank[key][ex['answer']] += 1
rows=[]
for i,name in enumerate(methods):
    ok=[]
    for ex in test:
        counts=table[i][features(ex)[i]]
        guess=min('LMNP',key=lambda c:(-counts[c],c))
        ok.append(int(guess==ex['answer']))
    rows.append(dict(input=name,n=len(test),correct=sum(ok),test_acc=mean(ok)))
with (ROOT/'data'/'shortcut_audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(rows)
