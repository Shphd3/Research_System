"""New occupation concepts, locked before the new behavior and mechanism analyses."""
from tasks import *
from qualify import qualify,boot
import torch
def create():
    cards=load('action',0)
    new=readtab('reserved_clues')
    assert len(set(w for w,_ in new))==len(new)==48 and not set(w for w,_ in new)&set(t[0] for t in jobs)
    for q in cards:
        name,act=new[2*q['g']+q['t']]
        piece=' David Smith '+fix(act,0)+'.'
        old=q['ids']
        s=106+q['order']*11
        prefix=tokenizer.decode(old[:s]);end=tokenizer.decode(old[s+11:])
        txt=(prefix+piece+end).replace('According to the story','According to the article')
        ids=tokens(txt)
        assert len(ids)==len(old)==137 and ids[s:s+11]==tokens(piece)
        assert tid(name) not in ids
        wrds=[new[2*q['g']+c][0] for c in (0,1)]+q['words'][2:]
        q.update(words=wrds,labels=[tid(a) for a in wrds],ids=ids,text=txt,short=txt[len(intros[0]):].strip(),mode='reserved')
    for r in cards:
        a=cards[r['phraseidx']];b=cards[r['otheridx']];cf=cards[r['cf']]
        assert r['ids'][:128]==a['ids'][:128]==b['ids'][:128]
        assert sum(u!=w for u,w in zip(r['ids'],a['ids']))==1
        assert sum(u!=w for u,w in zip(r['ids'],b['ids']))==1
        assert r['t']!=cf['t'] and r['ids'][128:]==cf['ids'][128:]
    file=out/'reserved_0.json'
    data=json.dumps(cards,ensure_ascii=False)
    if file.exists():assert file.read_text()==data
    else:file.write_text(data)
    print('locked',len(cards),hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    create()
    for case in sys.argv[1:]:
        with torch.no_grad():
            n,f=boot(case);rs,meta=qualify(n,f,case,0,'reserved')
            dump(case+'_reserved_gate.csv',[meta]);dump(case+'_reserved_qual.csv',rs)
            print(meta,flush=True);del n,f;torch.cuda.empty_cache()

