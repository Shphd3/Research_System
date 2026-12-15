"""Freeze two independent, rare-only fallback confirmation cohorts before course selection."""
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import argparse
import numpy as np
from data_generate import Codec, SEED, digest, dossier, dump, plan, render, snapshot, solve
from data_panel import CODES,E03,ROOT


def build(out):
    codec=Codec()
    words=dict(zip(CODES,codec.answers.tolist()))
    people=set();entities=[set() for _ in range(4)];occupied=set()
    for split in ('train','val','test'):
        with (E03/(split+'.jsonl')).open() as read:
            for line in read:
                d=json.loads(line);people.update(d['people'])
                for pp,e in zip(entities,d['entities']):pp.update(e)
                occupied.add(tuple(sorted([*d['people'],*itertools.chain.from_iterable(d['entities'])])))
    pe=sorted(people);en=[sorted(x) for x in entities]
    meta={}
    for n in (1,2):
        name=f'course_reserve{n}'
        rng=np.random.default_rng(SEED+1000*n);specs=plan((0,0,0,64),rng)
        rr={'orig':[],'key_edit':[]};questions=defaultdict(Counter);pairs=defaultdict(Counter)
        txt=out/(name+'.jsonl.partial')
        with txt.open('w') as output:
            for i,spec in enumerate(specs):
                while True:
                    chars=rng.choice(pe,3,replace=False).tolist()
                    roster=[rng.choice(pool,4,replace=False).tolist() for pool in en]
                    fp=tuple(sorted([*chars,*itertools.chain.from_iterable(roster)]))
                    if fp not in occupied:break
                occupied.add(fp)
                src=dict(split=name,id=f'{name}-unseen-{i}',people=chars,entities=roster)
                d=dossier(src,spec,i,rng)
                assert not any(k.lower() in d['question'].lower() for k in CODES)
                d['source_e03_id']=None;d['source_population']='new independent draw from E03 name/entity vocabulary'
                d['versions']={}
                for v in rr:
                    lines=render(d,v);q=d['question']
                    f,s,alias,u,g,pos,paths,insert=solve(lines,q,codec)
                    assert (f,s,alias,u)==(d['family_id'],3,d['query_alias'],d['u']) and (g==d['answer'])==(v=='orig')
                    text='\n'.join(lines)+'\n? '+q+'\nAnswer:'
                    ids=codec.ids(text);assert ids[pos[0]]==codec.one(' '+u) and ids[pos[1]]==words[g]
                    opts=d['choices']
                    row=dict(ids=ids,**{k:d[k] for k in ('family_id','shell_id','frequency','combo_id','middle','row_id')},
                             labels=opts.index(g),source_global_labels=CODES.index(g),answer_ids=words[g],choices=[words[k] for k in opts],
                             u_ids=codec.one(' '+u),u_choices=[codec.one(' '+k) for k in d['u_choices']],evidence_pos=pos,
                             path_answer_ids=[words[k] for k in paths],insert_pos=insert,lengths=len(ids))
                    rr[v].append(row);d['versions'][v]=dict(text=text,answer=g,evidence_pos=pos,path_answers=paths)
                a,b=rr['orig'][-1]['ids'],rr['key_edit'][-1]['ids'];assert Counter(a)==Counter(b)
                delta=[j for j,(x,y) in enumerate(zip(a,b)) if x!=y];assert len(delta)==2
                d['versions']['key_edit']['edit_pos']=delta
                d['text']=d['versions']['orig']['text'];d['evidence_pos']=rr['orig'][-1]['evidence_pos']
                questions[d['question']][d['answer']]+=1;pairs[d['question'],tuple(d['choices'])][d['answer']]+=1
                output.write(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
        txt.replace(out/(name+'.jsonl'))
        for counts,nd in ((questions,16),(pairs,4)):
            assert all(len(x)==nd and len(set(x.values()))==1 for x in counts.values())
        for v,rows in rr.items():
            fname=name+('' if v=='orig' else '_key_edit')+'.npz';snapshot(out/fname,rows,None,0,codec.pad)
        meta[name]=dict(items=len(specs),counts_by_family=[sum(k[0]==f for k in specs) for f in range(4)],input_seed=SEED+1000*n,
                        hashes={x.name:digest(x) for x in sorted(out.glob(name+'*')) if x.suffix in ('.npz','.jsonl')})
    dump(out/'reserve_manifest.json',dict(scope='untouched independent rare validation, optional preregistered candidate order; excluded from model selection/training and final confirmation test',source_entity_bag_ties=0,cohorts=meta))
    print(meta,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT);build(ap.parse_args().out)
