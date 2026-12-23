"""Balanced two-category context, disjoint blocks, two question phrasings."""
from pathlib import Path
import ast,json,sys,itertools
from tokenizers import Tokenizer
o=Path(sys.argv[1])
tok=Tokenizer.from_file(str(o.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
def enc(s):return tok.encode(s,add_special_tokens=False).ids
script=ast.parse(Path(__file__).with_name('facts.py').read_text())
txt=next(node for node in script.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='text' for t in node.targets))
pairs=[[r.split('|') for r in z.splitlines()] for z in ast.literal_eval(txt.value).strip().split('\n\n')]
names=[['person','craft','item','vehicle'],['professional','transport','artwork','ride']]
frames=[['I met a person who','I saw a craft that','I saw an item that','I saw a vehicle that'],
        ['There was a person who','There was a craft that','There was an item that','There was a vehicle that']]
panel=[]
for group,(c0,c1) in enumerate([(0,3),(1,2)]):
    for j,order,style,phr,t0,t1,q in itertools.product(range(16),range(2),range(2),range(2),range(2),range(2),range(2)):
        sides=[t0,t1]
        cats=[c0,c1]
        y=[2*c0+t0,2*c1+t1]
        doc='';sp=[None,None]
        for i in [order,1-order]:
            c=cats[i];clue=pairs[c][j][sides[i]]
            s=frames[style][c]
            doc+=(' ' if doc else '')+s
            lo=len(enc(doc))
            doc+=' '+clue
            sp[i]=[lo,len(enc(doc))]
            doc+='.'
        prompt=doc+' The '+names[phr][cats[q]]+' in the story was the'
        ids=enc(prompt)
        assert ids[:len(enc(doc))]==enc(doc)
        panel.append(dict(g=group*16+j,group=group,order=order,style=style,phrase=phr,q=q,cats=cats,correct=y[q],both=y,sp=sp,
                          ids=ids,suffix=len(enc(doc)),text=prompt))
for a,b in zip(panel[::2],panel[1::2]):
    assert len(a['ids'])==len(b['ids']) and sum(s!=t for s,t in zip(a['ids'],b['ids']))==1
    assert a['ids'][:a['suffix']]==b['ids'][:b['suffix']]
    assert a['ids'][-5:]==b['ids'][-5:]
assert len(set(r['text'] for r in panel))==len(panel)==2048
for a in panel:
    if a['phrase']:
        assert names[1][a['cats'][a['q']]] not in a['text'].rsplit('. The ',1)[0].split()
print(len(panel),'min/max',min(len(t['ids']) for t in panel),max(len(t['ids']) for t in panel))
(o/'questions.json').write_text(json.dumps(panel))
