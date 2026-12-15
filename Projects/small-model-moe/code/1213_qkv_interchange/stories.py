"""Generate two independent sets and one named illustration. Uses no model scores."""
from pathlib import Path
import argparse, hashlib, json, random, itertools
from tokenizers import Tokenizer

MODEL = Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official')
ARCHIVE = Path('/data/250010109/MoE_Router/experiments/1212_representation_geometry')
SEED = 1213202607
NAMES='Mary Sarah Anna Jane Amy Kate Susan Lisa Rose Laura Grace Rachel Emily Maria'.split()
COLORS='red blue green yellow pink orange purple brown white black gray silver gold'.split()
USES=dict(camera='take photos', jacket='stay warm', spoon='eat soup', phone='make calls',
          guitar='play music',calculator='do arithmetic',scissors='cut paper',wallet='carry money',
          bottle='carry water',ruler='measure length')
STYLES=('direct','use','rule')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def save(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def make(tok,idx,names,items,colors,order,owner,rule_order):
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    def single(s):
        assert len(enc(' '+s))==1, s
        return enc(' '+s)[0]
    assert len(set(names))==2 and len(set(items))==2 and len(set(colors))==4
    cids=list(map(single,colors))
    # Statements grouped by person. Order within each block can differ.
    label=[(j%2)^order[j//2] for j in range(4)]
    def pos(w,i):return 2*w+(i^order[w])
    def facts(kind='base'):
        parts=[]
        for j in range(4):
            w=j//2
            person=names[w^(kind=='person')]
            item=items[label[j]^(kind=='item'+str(w))]
            color=colors[j^(kind=='color'+str(w))]
            parts.append(f'{person} put her {item} in the {color} locker.')
        return ' '.join(parts[:2])+'\n\n'+' '.join(parts[2:])+'\n\n'
    def question(obj):return f'Question: Where is {obj}?\nAnswer: It is in the'
    def raw(w,i):return question(f"{names[w]}'s {items[i]}")
    def rule(c,flip):
        phrases=[f'The code "{USES[items[i]]}" means the {items[i^flip]}.' for i in (rule_order,1-rule_order)]
        return 'Game rules: '+' '.join(phrases)+'\n\n'+question(f'{names[owner]}\'s item for the code "{USES[items[c]]}"')
    base=facts()
    direct=[base+raw(w,i) for w,i in itertools.product(range(2),repeat=2)]
    variants=['item0','item1','color0','color1','person']
    direct+=[facts(k)+raw(0,0) for k in variants]
    use=[base+question(f'the item {names[owner]} uses to {USES[it]}') for it in items]
    rules=[base+rule(c,flip) for c in (0,1) for flip in (0,1)]
    words={'direct':direct,'use':use,'rule':rules}
    ids={s:list(map(enc,words[s])) for s in STYLES}
    gold={'direct':[pos(w,i) for w in (0,1) for i in (0,1)],
          'use':[pos(owner,i) for i in (0,1)],
          'rule':[pos(owner,c^flip) for c in (0,1) for flip in (0,1)]}
    assert all(len(set(map(len,ids[s])))==1 for s in STYLES)
    ori=ids['direct'][0]
    where=[j for j,t in enumerate(ori) if t in cids]
    assert where==[6,15,24,33] and [ori[j] for j in where]==cids
    npre=ori.index(enc('Question')[0])
    for s in STYLES:
        for seq in ids[s][:len(gold[s])]:
            assert seq[:npre]==ori[:npre] and seq[-1]==ori[-1]
    def diff(a,b):return [j for j,(x,y) in enumerate(zip(a,b)) if x!=y]
    for j,k in enumerate(variants):
        exp=[[3,12],[21,30],[6,15],[24,33],[0,9,18,27]][j]
        assert diff(ori,ids['direct'][4+j])==exp
    for j in range(4):
        assert len(diff(ids['direct'][j],ids['direct'][j^1]))==1
        assert len(diff(ids['direct'][j],ids['direct'][j^2]))==1
        a,b=ids['rule'][j],ids['rule'][j^1]
        assert sorted(a)==sorted(b) and len(diff(a,b))==2
        assert a[a.index(enc('Question')[0]):]==b[b.index(enc('Question')[0]):]
    return dict(family=idx,names=names,items=items,colors=colors,owner=owner,order=order,
                rule_order=rule_order,labels=label,cids=cids,where=where,gold=gold,texts=words,ids=ids)

def build(out):
    out.mkdir(exist_ok=False)
    earlier=json.loads((ARCHIVE/'inputs/manifest.json').read_text())
    hashes={k:sha(MODEL/k) for k in ['model.safetensors','tokenizer.json','config.json']}
    assert all(earlier['sha256'][k]==v for k,v in hashes.items())
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    example=make(tok,-1,['Alice','Emma'],['camera','jacket'],COLORS[:4],[0,0],0,0)
    pool=[x for x in NAMES if len(tok.encode(' '+x).ids)==len(tok.encode(x).ids)==1]
    assert len(pool)>=8
    # For fixed-length batching keep only templates passing position and length invariants.
    sizes={s:len(example['ids'][s][0]) for s in STYLES}
    seen=set()
    panels={}
    for split,seed,n in [('smoke',SEED+1,4),('full',SEED,128)]:
        rng=random.Random(seed)
        rng_order=list(itertools.product(range(2),repeat=4))*(n//16+1)
        rng.shuffle(rng_order)
        rows=[]
        for i in range(n):
            u,v,w,t=rng_order[i] if n<16 else (0,0,0,0)
            if n>=16:
                if not i:
                    ords=list(itertools.product(range(2),repeat=4))*(n//16)
                    rng.shuffle(ords)
                u,v,w,t=ords[i]
            for trial in range(100):
                names=rng.sample(pool,2); items=rng.sample(list(USES),2); colors=rng.sample(COLORS,4)
                key=(tuple(names),tuple(items),tuple(colors))
                if key in seen: continue
                ex=make(tok,i,names,items,colors,[u,v],w,t)
                if not all(len(ex['ids'][s][0])==sizes[s] for s in STYLES):continue
                rows.append(ex); seen.add(key);break
            else: raise RuntimeError('could not align')
        panels[split]=rows
    panels['example']=[example]
    for split,rows in panels.items():
        (out/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    # Check the two alternatives are distinct before accessing model scores.
    for s in STYLES:
        assert all(x!=y for x,y in zip(example['gold'][s][::2],example['gold'][s][1::2]))
    meta=dict(seed=SEED,model=str(MODEL),sha256=hashes,code=sha(__file__),sizes=sizes,eligible_names=pool,
              files={f.name:sha(f) for f in out.glob('*.jsonl')},counts={k:len(v) for k,v in panels.items()})
    save(out/'manifest.json',meta);print(meta)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path)
    build(a.parse_args().out)
