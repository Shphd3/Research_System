"""Render the same two blind alternative confirmations with opaque prompts or a constant legend."""
import hashlib
import json
from pathlib import Path

import numpy as np

from data_control_sources import write_json
from data_generate import Codec,digest
from data_panel import filename
from data_single import LEGEND,FILE_GUIDE,SIGNPOST,SINGLE
from data_single_audit import interpret


def run():
    original=json.loads((SIGNPOST/'auto_reserve_manifest.json').read_text());codec=Codec()
    for destination,legend in [(SINGLE,False),(LEGEND,True)]:
        destination.mkdir(parents=True,exist_ok=True);groups={}
        for name in ('auto_reserve1','auto_reserve2'):
            incoming=SIGNPOST/(name+'.jsonl');assert digest(incoming)==original['cohorts'][name]['file_sha256'][incoming.name]
            docs=[json.loads(l) for l in incoming.open()];hashes={}
            for view in ('orig','key_edit'):
                ref=SIGNPOST/filename(name,view);assert digest(ref)==original['cohorts'][name]['file_sha256'][ref.name]
                with np.load(ref) as old:bank=dict(old)
                texts=[]
                for i,d in enumerate(docs):
                    r=d['versions'][view];pos,tail=r['text'].split('\n? ');q,guide,end=tail.splitlines();assert q==d['question'] and end=='Answer:' and guide==d['signpost']
                    raw=pos+('\n'+FILE_GUIDE if legend else '')+'\n? '+q+'\nAnswer:'
                    f,paths,u,gold,spans,asked=interpret(raw);assert (f,q,u,gold)==(d['family_id'],asked,d['u'],r['answer']) and paths==r['path_answers']
                    tok=codec.tok.encode(raw,add_special_tokens=False);texts.append(tok.ids)
                    assert all(tok.offsets[p][0]<=a and tok.offsets[p][1]==b for (a,b),p in zip(spans,bank['evidence_pos'][i]))
                    r['text']=raw;r['fingerprint']=hashlib.sha256(raw.encode()).hexdigest()
                    if view=='orig':d['text']=d['prompt']=raw
                lens=np.array(list(map(len,texts)),dtype=np.int32);seq=np.full((len(lens),lens.max()),codec.pad,np.int32)
                for i,ids in enumerate(texts):seq[i,:lens[i]]=ids
                bank['input_ids']=seq;bank['lengths']=lens
                if legend:bank['insert_pos']+=len(codec.ids(FILE_GUIDE+'\n'))
                out=destination/ref.name;tmp=out.with_suffix('.partial')
                with tmp.open('wb') as fp:np.savez_compressed(fp,**bank)
                tmp.replace(out);hashes[out.name]=digest(out)
            for d in docs:
                del d['signpost']
                if legend:d['global_legend']=FILE_GUIDE
            out=destination/(name+'.jsonl');tmp=out.with_suffix('.partial');tmp.write_text(''.join(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n' for d in docs));tmp.replace(out);hashes[out.name]=digest(out)
            groups[name]=dict(n=len(docs),each_family=64,only_frequency=1,files_sha256=hashes)
        write_json(destination/'auto_reserve_manifest.json',dict(cohorts=groups,condition='constant-four-file-legend' if legend else 'opaque-cues',
           paired_source_sha256=digest(SIGNPOST/'auto_reserve_manifest.json'),scope='same new 512 semantic records rendered in three conditions. A used cohort in one condition is no longer independently blind to that same semantic cohort in any other condition.'))
        print('paired reserves',destination,flush=True)


if __name__=='__main__':run()
