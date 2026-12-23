"""Move a nine-token neutral sentence to offset both evidence positions, without changing the bag of tokens."""
from tasks import *
from qualify import qualify,boot
import torch
def create(source):
    cards=load(source,0)
    name=source+'shift'
    for q in cards:
        w=q['ids']
        y=w[:40]+w[49:128]+w[40:49]+w[128:]
        assert sorted(w)==sorted(y)
        txt=tokenizer.decode(y);assert tokens(txt)==y
        assert w[106:128]==y[97:119] and w[128:]==y[128:]
        q.update(text=txt,ids=y,short=tokenizer.decode(y[97:]),mode=name,slot=q['slot']-9)
    target=out/f'{name}_0.json'
    data=json.dumps(cards,ensure_ascii=False)
    if target.exists():assert target.read_text()==data
    else:target.write_text(data)
    print(name,len(cards),cards[0]['short'],hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    for source in ['action','reserved']:create(source)
    for case in sys.argv[1:]:
        with torch.no_grad():
            n,f=boot(case)
            for s in ['actionshift','reservedshift']:
                rs,meta=qualify(n,f,case,0,s)
                dump(case+'_'+s+'_gate.csv',[meta]);dump(case+'_'+s+'_qual.csv',rs);print(meta,flush=True)
            del n,f;torch.cuda.empty_cache()

