"""Generate position-audited two-hop permutation lookups and disjoint paired editions."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import random
import numpy as np
from tokenizers import Tokenizer

ROOT = Path('/data/250010109/MoE_Router/experiments/1201_spectral_training/data')
TOKENIZER = Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official/tokenizer.json')
LEFT, RIGHT = 'ABCD', 'WXYZ'
RULE = [0,2,3,1, 1,3,2,0, 2,0,1,3, 3,1,0,2]
FREQ = [16,8,3,1, 8,16,1,3, 3,1,16,8, 1,3,8,16]
CODE = ['LMNP','NLPM','MPLN','PNML']
STATES = range(4)
CANDIDATES = 'LMNP'
def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()
def data_key(tables, c, start):
    return digest(json.dumps([sorted(tables.items()),c,start],separators=(',',':')))
def flip_table(table, slot, other):
    tab=list(table);tab[slot],tab[other]=tab[other],tab[slot]
    return ''.join(tab)
def solve(tables,c,start):
    a,b=divmod(c,4);mid=int(tables[LEFT[a]][start]);end=int(tables[RIGHT[b]][mid]);return mid,end,CODE[RULE[c]][end]
def render(case,variant):
    rows=''.join(f'{key}:{case["tables"][key]}\n' for key in case['order'])
    q=f'{case["start"]} {LEFT[case["c"]//4]} {RIGHT[case["c"]%4]}'
    if variant=='long':rows+=case['filler']
    if variant=='hint':q+=' family '+['red','blue','green','black'][RULE[case['c']]]
    if variant=='oracle':q+=' end '+str(case['end'])
    if variant=='end':q+=' endpoint'
    return rows+q+' ='
def parse_and_score(text):
    """Independent textual evaluator. Decode the subject rows and infer the rule from two labels."""
    lines=text.splitlines()
    fields=lines[-1].split()
    start,left,right=int(fields[0]),fields[1],fields[2]
    matrix={k:v for k,v in re.findall(r'^([ABCDWXYZ]):([0-3]{4})$',text,re.M)}
    assert len(matrix)==4 and all(sorted(x)==list('0123') for x in matrix.values())
    mid=int(matrix[left][start]);end=int(matrix[right][mid])
    # Independent explicit rule table, keyed by combination names.
    groups=[('AW','BZ','CX','DY'),('AZ','BW','CY','DX'),('AX','BY','CW','DZ'),('AY','BX','CZ','DW')]
    family=next(i for i,g in enumerate(groups) if left+right in g)
    return mid,end,['LMNP','NLPM','MPLN','PNML'][family][end]
def single(tokenizer,txt):
    ids=tokenizer.encode(txt,add_special_tokens=False).ids
    if len(ids)!=1:raise ValueError(txt)
    return ids[0]
def make_split(name,counts,seed,occupied):
    rng=random.Random(seed);units=[]
    fillers=[f'R{k:02d}:' for k in range(16)]
    for c,n in enumerate(counts):
        a,b=divmod(c,4)
        # Each complete group of 64 has every start x gold x first/second evidence order.
        strata=[]
        while len(strata)<n:
            block=[(s,e,p,q) for s in STATES for e in STATES for p in range(2) for q in range(2)]
            rng.shuffle(block);strata.extend(block)
        for s,end,la,lb in strata[:n]:
            while True:
                full={k:''.join(rng.sample(list('0123'),4)) for k in LEFT+RIGHT}
                aa,bb=LEFT[a],RIGHT[b]
                aa2=rng.choice([v for v in LEFT if v!=aa]);bb2=rng.choice([v for v in RIGHT if v!=bb])
                mid=int(full[aa][s])
                # A uniform permutation conditionally targeting a balanced answer.
                full[bb]=flip_table(full[bb],mid,full[bb].index(str(end)))
                order=[[aa,aa2],[bb,bb2]]
                if la:order[0].reverse()
                if lb:order[1].reverse()
                order=sum(order,[]);tables={k:full[k] for k in order}
                j=rng.choice([v for v in STATES if v!=mid])
                fp=dict(tables);fp[bb]=flip_table(fp[bb],mid,j)
                ct=dict(tables);ct[bb2]=flip_table(ct[bb2],mid,j)
                hashes=[data_key(t,c,s) for t in (tables,fp,ct)]
                # Both displayed definitions/order-independent membership and all counterfactuals are deduped.
                if not occupied.intersection(hashes):break
            occupied.update(hashes)
            # 16 unique irrelevant record names, 8 tokens per line (R, digit, digit, colon, three digits, newline).
            filler=''.join(k+''.join(rng.choices('0123',k=3))+'\n' for k in fillers)
            units.append(dict(c=c,start=s,middle=mid,end=end,order=order,tables=tables,edits=[fp,ct],source_tags=[aa,bb],control_tags=[aa2,bb2],fingerprints=hashes,filler=filler,swapped=[mid,j]))
    rng.shuffle(units)
    return units
def write_split(root,name,units,tok,manifest):
    base_choices=np.array([single(tok,' '+s) for s in CANDIDATES],np.int32)
    dig_choices=np.array([single(tok,str(s)) for s in STATES],np.int32)
    variants=['base','hint','end','oracle']+(['flip','ctrl','long'] if name!='train' else [])
    for variant in variants:
        arrays=defaultdict(list);seqs=[]
        meta_file=root/(name+'.jsonl') if variant=='base' else None
        out=meta_file.open('w') if meta_file else None
        for ix,base in enumerate(units):
            case=base
            if variant in ('flip','ctrl'):
                case=dict(base,tables=base['edits'][int(variant=='ctrl')])
            text=render(case,variant);mid,end,label=parse_and_score(text)
            assert (mid,end,label)==solve(case['tables'],case['c'],case['start'])
            assert (label!=CODE[RULE[base['c']]][base['end']])==(variant=='flip')
            assert all(sorted(t)==list('0123') for t in case['tables'].values())
            target=str(end) if variant=='end' else ' '+label
            enc=tok.encode(text,add_special_tokens=False)
            full=tok.encode(text+target,add_special_tokens=False)
            assert full.ids[:-1]==enc.ids
            source=[];control=[];edges=[]
            pos={a:i for i,(a,b) in enumerate(enc.offsets) if b==a+1}
            for key,distractor,slot in zip(case['source_tags'],case['control_tags'],(case['start'],mid)):
                char=text.index(key+':')+2+slot;charctrl=text.index(distractor+':')+2+slot
                source.append(pos[char]);control.append(pos[charctrl]);edges.append([slot,int(text[char])])
                assert tok.decode([enc.ids[pos[char]]])==text[char]
            vals=dict(lengths=len(enc.ids),labels=full.ids[-1],combo=case['c'],family=RULE[case['c']],freq=FREQ[case['c']],start=case['start'],middle=mid,end=end,evidence_pos=source,alt_evidence_pos=control,base_id=ix,distance=len(enc.ids)-1-source[0])
            for k,v in vals.items():arrays[k].append(v)
            seqs.append(enc.ids)
            if out:
                row=dict(id=f'{name}-{ix:05d}',prompt=text,answer=label,gold=vals,edges=edges,tables=case['tables'],order=case['order'],read_tables=case['source_tags'],unrelated_tables=case['control_tags'],fingerprints=case['fingerprints'],swap_slots=case['swapped'])
                out.write(json.dumps(row,separators=(',',':'))+'\n')
        if out:out.close()
        width=max(map(len,seqs));ids=np.zeros((len(units),width),np.int32)
        for i,row in enumerate(seqs):ids[i,:len(row)]=row
        path=root/(name+('' if variant=='base' else '_'+variant)+'.npz')
        np.savez(path,input_ids=ids,choices=dig_choices if variant=='end' else base_choices,**{k:np.asarray(v,np.int32) for k,v in arrays.items()})
        checks=dict(examples=len(units),min_length=min(arrays['lengths']),max_length=width,nonpadding_tokens=sum(arrays['lengths']),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest['files'][path.name]=checks
        print(path.name,checks,flush=True)
def generate(output):
    output.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(TOKENIZER));seen=set()
    train_counts=list(np.floor(np.array(FREQ)*16000/112).astype(int))
    for i in np.argsort(-(np.array(FREQ)*16000/112-train_counts))[:16000-sum(train_counts)]:train_counts[i]+=1
    manifest=dict(schema=1,tokenizer_sha256=hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),rule_table=RULE,freq_table=FREQ,files={})
    for name,counts,seed in [('train',train_counts,120101),('val',[128]*16,120102),('test',[256]*16,120103)]:
        units=make_split(name,counts,seed,seen);write_split(output,name,units,tok,manifest)
    manifest['unique_rendering_fingerprints']=len(seen)
    assert len(seen)==3*(16000+2048+4096)
    assert np.all(np.asarray(FREQ).reshape(4,4).sum(0)==28) and np.all(np.asarray(FREQ).reshape(4,4).sum(1)==28)
    for name in ('val','test'):
        x=np.load(output/(name+'.npz'));f=np.load(output/(name+'_flip.npz'));c=np.load(output/(name+'_ctrl.npz'));l=np.load(output/(name+'_long.npz'))
        assert np.all(f['labels']!=x['labels']) and np.array_equal(c['labels'],x['labels'])
        assert np.all(l['lengths']-x['lengths']==128)
        for combo in range(16):
            idx=x['combo']==combo
            assert len(set(Counter(x['labels'][idx]).values()))==1
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT);generate(p.parse_args().out)
