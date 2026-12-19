from pathlib import Path
import json, os
import numpy as np
from tokenizers import Tokenizer
ROOT=Path(os.environ['COND_DIR'])
TOK=Tokenizer.from_file(str(Path(os.environ['OURO_DATA'])/'input/ouro/tokenizer.json'))
SHOPS='Lake Hill Pine Stone West East North South'.split()
ITEMS='book cup key ring lamp pen hat bag bike car ball apple bottle phone box toy'.split()
CODES='red blue orange black gray yellow green silver gold brown white pink'.split()
def enc(s):return TOK.encode(s,add_special_tokens=False).ids
def token(s):
    v=enc(' '+s)
    assert len(v)==1,s
    return v[0]
WORDS=SHOPS+ITEMS+CODES
assert len(set(map(token,WORDS)))==len(WORDS)
FORMS=[
 ("Pickup codes for today:\n","At {s}, the code for the {i} is","At {s}, the code for the {i} is"),
 ("Pickup codes for today:\n","Store: {s} | Item: {i} | Code:","Store: {s} | Item: {i} | Code:"),
 ("Look up the pickup code in the list.\n","Store {s}, {i}:","Store {s}, {i}:"),
 ("Here are the pickup codes:\n","At {s}, the {i} has code","Question: What is the code for the {i} at {s}?\nAnswer: The code is")]
def make(seed,reps,donor=False):
    rng=np.random.default_rng(seed)
    out=[]
    for rep in range(reps):
        for pair in range(4):
            for group in range(4):
                if donor==(group==pair):continue
                for k in (0,2):
                    out.append(dict(table=len(out),pair=pair,group=group,k=k,
                        codes=rng.choice(CODES,4,replace=False).tolist(),
                        order=rng.permutation(4).tolist(),history=rng.permutation(44).tolist()))
    return out

def prompts(rows,form,history):
    head,rec,ask=FORMS[form]
    xs=[];labels=[];ids=[];pos=[];tokens=[];codes=[];maps=[]
    for row in rows:
        pair,g,k=row['pair'],row['group'],row['k']
        cond=[dict(s=SHOPS[2*pair+j//2],i=ITEMS[4*g+k+j%2]) for j in range(4)]
        hist=''
        if history:
            freq=[1,21,21,1] if history==1 else [21,1,1,21]
            hist_ids=np.repeat(np.arange(4),freq)[row['history']]
            assert np.array_equal(np.bincount(hist_ids),freq)
            hist='Past requests (store and item only):\n'+''.join(' {s} {i}\n'.format(**cond[j]) for j in hist_ids)+'\n'
        txt=hist+head+''.join(rec.format(**cond[j])+' '+row['codes'][j]+'.\n' for j in row['order'])+'\n'
        # Terminal newlines may merge when the prefix is tokenized in isolation.
        sample=TOK.encode(txt+ask.format(**cond[0]),add_special_tokens=False)
        n=next(i for i,(start,end) in enumerate(sample.offsets) if start==len(txt))
        prefix=sample.ids[:n]
        words=[token(c) for c in row['codes']]
        loc=[prefix.index(w) for w in words]
        assert all(prefix.count(w)==1 for w in words)
        assert list(np.argsort(loc))==row['order']
        for j in range(4):
            q=enc(txt+ask.format(**cond[j]))
            assert q[:len(prefix)]==prefix and all(enc(txt+ask.format(**cond[j])+' '+row['codes'][w])==q+[words[w]] for w in range(4))
            locs=[len(prefix)+q[len(prefix):].index(token(cond[j][c])) for c in ('s','i')]
            xs.append(q);labels.append(j);ids.append(row['table']);pos.append(loc)
            codes.append(words);tokens.append(locs);maps.append([2*pair+j//2,4*g+k+j%2])
    X=np.array(xs)
    assert len(set(X[:,-1]))==1 and len(set(map(tuple,tokens)))==1
    assert np.all((X!=X[np.arange(len(X))^3]).sum(1)==2)
    return dict(x=X,label=np.array(labels),table=np.array(ids),pos=np.array(pos),
                loc=np.array(tokens),code=np.array(codes),cell=np.array(maps))
