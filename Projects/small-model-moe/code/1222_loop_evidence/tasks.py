"""Balanced counterfactual cards with visible clues. No model-based selection."""
import itertools,json,hashlib
from analysis16 import *
from tokenizers import Tokenizer
tokenizer=Tokenizer.from_file(str(out.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
def tokens(s):return tokenizer.encode(s,add_special_tokens=False).ids
def tid(s):
    t=tokens(' '+s)
    assert len(t)==1,(s,t)
    return t[0]
intro='The following short account appeared in a paper. It was part of a series about life in the area. The paper came out every Friday and was available at the library and at several shops in town. Each account was printed on a separate page. Some of the accounts were long and others were short. The editor invited readers to send in their own stories for the next issue. The latest edition included the following item on the last page.'
intros=[intro+' It was sent in by a reader last week. Here is the full text of the item.',intro+' It was printed without any further comment from the editor, who had received it the previous week.']
def readtab(name):return [s.split('|') for s in Path(__file__).with_name(name+'.txt').read_text().strip().splitlines()]
jobs=readtab('clues');animals=readtab('animals')
assert len(jobs)==48 and len(animals)==24
def fix(s,v):
    l=len(tokens(' '+s))
    phrase=s+[{8:'',7:' recently',6:' last week'},{8:'',7:' yesterday',6:' on Monday'}][v][l]
    assert len(tokens(' '+phrase))==8
    return phrase
def job(g,j,v,mode):
    word=jobs[2*g+j][0]
    if mode.endswith('direct'):
        s=['held a full time job as a ','had a full time job as a '][v]+word
    else:
        s=fix(jobs[2*g+j][v+1],v)
        assert tid(word) not in tokens(' '+s)
    return s
def make(v,mode):
    binding=mode.startswith('bind')
    prefix=intros[v]
    tasks=[]
    assert len(tokens(prefix))==106
    for g,order,t,l,phrase,q in itertools.product(range(24),range(2),range(2),range(1 if binding else 2),range(2),range(2)):
        words=[jobs[2*g+i][0] for i in range(2)]
        cats=[(2*g+i+(g//12)*3)%24 for i in [0,1]]
        other=[animals[i][0] for i in cats]
        first=' David Smith '+job(g,t,v,mode)+'.'
        if binding:
            second=' Michael Jones '+job(g,1-t,v,mode)+'.'
            suffix=' According to the short '+(['story','report'] if not v else ['report','account'])[phrase]+', '+['David','Michael'][q]+' was a'
            answer=t^q
        else:
            second=' An animal '+fix(animals[cats[l]][v+1],v)+'.'
            suffix=(' According to the story, the ' if not v else ' In this short account, the ')+[['person','worker'],['animal','creature']][q][phrase]+' was a'
            answer=t if q==0 else 2+l
        assert len(tokens(first))==len(tokens(second))==11,(first,second,tokens(second))
        slots=[first,second][::1-2*order]
        text=prefix+''.join(slots)+suffix
        ids=tokens(text)
        assert len(ids)==137,(len(ids),suffix,slots)
        assert ids[106:117]==tokens(slots[0]) and ids[117:128]==tokens(slots[1])
        choices=[tid(w) for w in words+other]
        idx=len(tasks)
        tasks.append(dict(g=g,v=v,mode=mode,order=order,t=t,l=l,phrase=phrase,q=q,labels=choices,words=words+other,
                          y=answer,slot=106+11*(order^q),ids=ids,text=text,short=text[len(prefix):].strip(),
                          id=idx,phraseidx=idx^2,otheridx=idx^1,cf=idx^(4 if binding else 8)))
    for r in tasks:
        a=tasks[r['phraseidx']];b=tasks[r['otheridx']];cf=tasks[r['cf']]
        assert r['ids'][:128]==a['ids'][:128]==b['ids'][:128]
        assert sum(u!=w for u,w in zip(r['ids'],a['ids']))==1
        assert sum(u!=w for u,w in zip(r['ids'],b['ids']))==1
        assert r['t']!=cf['t'] and r['ids'][128:]==cf['ids'][128:]
        if binding:assert sorted(r['ids'])==sorted(cf['ids'])
    target=out/f'{mode}_{v}.json'
    target.write_text(json.dumps(tasks,ensure_ascii=False))
    return dict(mode=mode,v=v,prompts=len(tasks),independent=24,name='David Smith',tokens=len(ids),hash=hashlib.sha256(target.read_bytes()).hexdigest())
modes=['direct','action','bind_direct','bind_action']
def load(mode,v):return json.loads((out/f'{mode}_{v}.json').read_text())
if __name__=='__main__':
    stats=[make(v,mode) for v in [0,1] for mode in modes]
    dump('stimuli.csv',stats)
    for mode in modes:
        print(mode,load(mode,0)[0]['short'])

