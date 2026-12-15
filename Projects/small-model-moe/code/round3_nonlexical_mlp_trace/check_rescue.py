from data import *
from engine import Engine,torch
from choose import loadvec
from frozen import append
@torch.inference_mode()
def run(m):
    e=Engine(m);e.fp32=True;e.matched_batch=3
    dest=OUT/f'matched_rescue_{m}.jsonl'
    seen={r['id'] for r in content(dest)} if dest.exists() else set()
    with dest.open('a') as f:
        for src in ('history','proof','natural'):
            rows=content(OLD/'proofwriter_verified.jsonl' if src=='history' else OUT/(src+'_panel.jsonl'))
            settings={r['id']:r for r in content(OUT/f'{src}_{m}_follow.jsonl') if 'rescue0' in r['jobs']}
            for c in rows:
                if c['id'] not in settings or c['id'] in seen:continue
                r=settings[c['id']];e.setup(c);l,k=r['layers'][0]
                donor=r['donors'][0]['id'];ref='history' if src=='history' else 'proof'
                v=loadvec(m,ref,donor)[l,1 if k=='attention' else 2].astype('float32')-e.cap[l,k][0,e.query].float().cpu().numpy()
                jobs=[('identity','heads',[]),('rescue','rescue',(l,k,v)),('sham','sham',(l,k,v))]
                z=e.runjobs(jobs,batch=3);append(f,dict(model=m,corpus=src,id=c['id'],family=c['family'],base=e.base,jobs=z))
if __name__=='__main__':run(sys.argv[1])
