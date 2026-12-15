from data import OUT,content
from choose import design
from engine import Engine,headsets,controls,torch
from frozen import append
import sys
@torch.inference_mode()
def run(m):
    e=Engine(m);e.fp32=True;e.matched_batch=4
    cfg=design(m)
    dest=OUT/f'matched_fp32_{m}.jsonl'
    seen={r['id'] for r in content(dest)} if dest.exists() else set()
    with dest.open('a') as f:
        for src in ('proof','natural'):
            for c in content(OUT/(src+'_panel.jsonl')):
                if c['id'] in seen:continue
                e.setup(c);old,random=headsets(e.r,c['family'])
                conf=cfg.get(c['id'],cfg['external']);new=conf['new_heads']
                jobs=[('identity','heads',[]),('old','heads',old),('oldrand','heads',random),('new','heads',new),('newrand','heads',controls(e.r,new))]
                if m=='qwen06':jobs += [('ov','ov',old),('ovrand','ovrand',old)]
                for l,k in conf['layers']:
                    jobs.extend([('layer','patch',(l,k)),('layerrand','random',(l,k))])
                append(f,dict(id=c['id'],model=m,corpus=src,family=c['family'],base=e.base,jobs=e.runjobs(jobs,batch=4)))
if __name__=='__main__':run(sys.argv[1])
