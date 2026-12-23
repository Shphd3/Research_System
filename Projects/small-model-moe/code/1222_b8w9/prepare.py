"""Lock text, labels and old model identities without looking at any scores."""
from tasks import fix,tid,tokenizer,tokens,readtab
from pathlib import Path
import os,hashlib,json,csv
target=Path(os.environ['H17_OUT'])
old=Path(os.environ['EV_OUT'])
folder=Path(os.environ['H17_LOG'])
here=Path(__file__).parent
jobs=[line.split('|') for line in (here/'fresh.txt').read_text().splitlines()]
assert len(jobs)==len(set(w for w,t in jobs))==48
assert not set(w for w,t in jobs)&set(r[0] for tag in ('clues','reserved_clues') for r in readtab(tag))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
rows=[]
for row in csv.DictReader((Path(os.environ['EV_LOG'])/'weights.csv').open()):
    if 'base' not in row['checkpoint']:continue
    base=old.parent/'1220_pair/d384'
    assert digest(base/'run_base'/('weights_%06d.pt'%int(row['step'])))==row['sha256']
    assert digest(base/'src/v7_arch.py')==row['source']
    rows.append([row['checkpoint'],row['sha256']])
for name in ['action_0','reserved_0','action_1','actionshift_0','fresh_0']:
    src=old/('action_0.json' if name=='fresh_0' else name+'.json')
    cards=json.loads(src.read_text())
    if name=='fresh_0':
        for r in cards:
            label,clue=jobs[2*r['g']+r['t']]
            loc=106+11*r['order']
            ids=r['ids']
            txt=tokenizer.decode(ids[:loc])+' David Smith '+fix(clue,0)+'.'+tokenizer.decode(ids[loc+11:])
            words=[jobs[2*r['g']+i][0] for i in range(2)]+r['words'][2:]
            r.update(words=words,labels=[tid(w) for w in words],text=txt,ids=tokens(txt),short=tokenizer.decode(tokens(txt)[106:]).strip(),mode='fresh')
            assert not set(r['labels'][:2])&set(r['ids']),r['short']
        src=target/'fresh_0.json'
        blob=json.dumps(cards,ensure_ascii=False)
        if src.exists():assert src.read_text()==blob
        else:src.write_text(blob)
    assert len(cards)==768
    for i,r in enumerate(cards):
        start=(97 if 'shift' in name else 106)+11*r['order']
        assert len(r['ids'])==137 and tokenizer.decode(r['ids'][start:start+2])==' David Smith'
        assert r['ids'][start+10]==tokens('.')[0]
        assert r['q']==i%2 and r['g']==i//32 and r['id']==i and r['cf']==i^8
        assert r['ids'][:128]==cards[i^1]['ids'][:128]==cards[i^2]['ids'][:128]
        assert sum(i!=j for i,j in zip(r['ids'],cards[i^1]['ids']))==1
        assert r['labels'][r['t']]==tid(r['words'][r['t']])
        assert cards[i^8]['t']==1-r['t']
    rows.append([name,digest(src)])
with (folder/'inputs.csv').open('w') as f:
    csv.writer(f).writerows([['asset','sha256']]+rows)
print(rows)
