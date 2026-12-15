"""Independent preregistered confirmation cohorts for self-generated two-pass routing."""
from collections import Counter,defaultdict
import json
import hashlib
from pathlib import Path
import numpy as np

from data_control_sources import write_json
from data_cue import literal,cue_pieces
from data_generate import Codec,digest,dossier,plan,snapshot
from data_panel import CODES,ROOT,filename
from data_single import SINGLE,SIGNPOST,sources,instruction,records
from data_single_audit import interpret,bag


def generate():
    codec=Codec();words=dict(zip(CODES,codec.answers.tolist()));people,pools,seen=sources(ROOT)
    for root in (SINGLE,SIGNPOST):
        for name in ('val','course_reserve1','course_reserve2','diagnostic'):
            with (root/(name+'.jsonl')).open() as src:
                for line in src:seen.add(bag(json.loads(line)))
    previous=len(seen);cohorts={}
    for j in (1,2):
        name=f'auto_reserve{j}';rng=np.random.default_rng(12540029+j*127);specs=plan((0,0,0,64),rng)
        panels={'orig':[],'key_edit':[]};counts=defaultdict(Counter)
        path=SIGNPOST/(name+'.jsonl');tmp=path.with_suffix('.partial')
        with tmp.open('w') as f:
            for i,s in enumerate(specs):
                while True:
                    src=dict(id=None,split=name,people=rng.choice(people,3,replace=False).tolist(),entities=[rng.choice(g,4,replace=False).tolist() for g in pools]);finger=tuple(sorted(src['people']+[x for g in src['entities'] for x in g]))
                    if finger not in seen:break
                seen.add(finger);d=dossier(src,s,i,rng);d['question']=q=literal(d);d['signpost']=inst=instruction(d['family_id']);opts=d['choices']
                parts=(*d['cue_parts'],d['query_alias']);assert cue_pieces(codec.tok,'? '+q+'\n'+inst+'\nAnswer:',parts)==[codec.ids(' '+x) for x in parts]
                d['source_population']='fresh self-generated-bridge candidate confirmation; excluded all previous semantic cohorts'
                d['filler']=[];d['versions']={}
                for view in panels:
                    lines,paths=records(d,view);text='\n'.join(lines)+'\n? '+q+'\n'+inst+'\nAnswer:'
                    fam,derived,u,answer,span,got=interpret(text);assert derived==paths and fam==d['family_id'] and got==q and u==d['u']
                    assert (answer==d['answer'])==(view=='orig') and not any(w.lower() in q.lower() for w in CODES)
                    enc=codec.tok.encode(text,add_special_tokens=False);pos=[]
                    for a,b in span:
                        k,=[k for k,(s,e) in enumerate(enc.offsets) if s<=a and e==b];pos.append(k)
                    assert enc.ids[pos[0]]==codec.one(' '+u) and enc.ids[pos[1]]==words[answer]
                    panels[view].append(dict(ids=tuple(enc.ids),family_id=fam,shell_id=3,frequency=1,combo_id=d['combo_id'],row_id=i,
                        middle=d['middle'],u_ids=codec.one(' '+u),u_choices=[codec.one(' '+x) for x in d['u_choices']],
                        labels=opts.index(answer),source_global_labels=CODES.index(answer),answer_ids=words[answer],choices=[words[v] for v in opts],
                        path_answer_ids=[words[v] for v in paths],evidence_pos=pos,insert_pos=sum(len(codec.ids(x+'\n')) for x in lines)))
                    d['versions'][view]=dict(text=text,answer=answer,evidence_pos=pos,path_answers=paths,edit_pos=[],fingerprint=hashlib.sha256(text.encode()).hexdigest())
                p0,p1=(np.asarray(panels[v][-1]['ids']) for v in panels);delta=np.flatnonzero(p0!=p1);assert len(delta)==2 and np.array_equal(p0[delta],p1[delta[::-1]])
                d['versions']['key_edit']['edit_pos']=delta.tolist();d['text']=d['prompt']=d['versions']['orig']['text'];d['evidence_pos']=d['versions']['orig']['evidence_pos'];d['path_answers']=d['versions']['orig']['path_answers'];d['labels']=opts.index(d['answer']);d['answer_ids']=words[d['answer']]
                counts[q][d['answer']]+=1;counts[q,tuple(opts)][d['answer']]+=1
                f.write(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
        for k,c in counts.items():assert len(c)==(4 if isinstance(k,tuple) else 16) and len(set(c.values()))==1
        tmp.replace(path);hashes={path.name:digest(path)}
        for view,rr in panels.items():
            fname=SIGNPOST/filename(name,view,0);snapshot(fname,rr,None,0,codec.pad);hashes[fname.name]=digest(fname)
            with np.load(fname) as z:
                assert all(z['input_ids'][i,:z['lengths'][i]].tolist()==list(r['ids']) for i,r in enumerate(rr))
        cohorts[name]=dict(n=256,each_family=64,only_frequency=1,source_seed=12540029+j*127,file_sha256=hashes)
    assert len(seen)-previous==512
    write_json(SIGNPOST/'auto_reserve_manifest.json',dict(scope='two strictly independent, one-time confirmation cohorts for preregistered model-generated-bridge course candidates only',cohorts=cohorts,
               source_bags_preexcluded=previous,new_disjoint_bags=512,all_literal_questions_balanced_16=True,ordered_choices_balanced_4=True,
               validation='1024 rendered strings independently parsed and encoded; all counterfactuals exchange exactly two value-token coordinates, flip gold and preserve u'))
    print('self-generated bridge reserves ready',cohorts,flush=True)


if __name__=='__main__':generate()
