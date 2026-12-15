"""Check the actual Qwen token spans for both operator cues and the aliased person."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from data_generate import Codec,digest,dump
from data_panel import CUES,PEOPLE_CODES,ROOT,TEMPLATES


RARE='( {a} / {p} ) ~ {b}'
SHELLS=(*TEMPLATES[:3],RARE)


def literal(doc):
    a,b=doc['cue_parts']
    return SHELLS[doc['shell_id']].format(a=a,b=b,p=doc['query_alias'])


def cue_pieces(tokenizer,line,parts):
    encoded=tokenizer.encode(line,add_special_tokens=False);out=[]
    for word in parts:
        m=re.search(r'(?<![a-zA-Z])'+re.escape(word)+r'(?![a-zA-Z])',line)
        assert m,word
        indices=[k for k,(a,b) in enumerate(encoded.offsets) if b>m.start() and a<m.end()]
        out.append(tuple(encoded.ids[i] for i in indices))
    return out


def audit_vocab(root,codec):
    examples=[]
    for a in CUES[0]:
        for b in CUES[1]:
            for p in PEOPLE_CODES:
                parts=(a,b,p);expected=[tuple(codec.ids(' '+w)) for w in parts]
                for scheme,templates in [('v1',TEMPLATES),('aligned',SHELLS)]:
                    for s,template in enumerate(templates):
                        q=template.format(a=a,b=b,p=p)
                        seen=cue_pieces(codec.tok,'? '+q+'\nAnswer:',parts)
                        if scheme=='aligned':assert seen==expected,(q,seen,expected)
                        for role,w,actual,proper in zip(('first','second','alias'),parts,seen,expected):
                            examples.append(dict(scheme=scheme,shell=s,first=a,second=b,alias=p,role=role,word=w,
                                                 actual_ids=' '.join(map(str,actual)),target_ids=' '.join(map(str,proper)),same=actual==proper))
    file=root/'token_cue_audit.csv'
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=examples[0]);writer.writeheader();writer.writerows(examples)
    return len(examples)


def calibration(root):
    root.mkdir(parents=True,exist_ok=True);codec=Codec();n=1024
    with (ROOT/'val.jsonl').open() as f:docs=[json.loads(next(f)) for _ in range(n)]
    assert len(docs)==n and sum(d['frequency']==1 for d in docs)==256
    source=json.loads((ROOT/'data_manifest.json').read_text())['file_sha256']
    out={};changed=0
    for var,filename in (('orig','val.npz'),('key_edit','val_key_edit.npz')):
        assert digest(ROOT/filename)==source[filename]
        with np.load(ROOT/filename) as raw:bank={k:raw[k][:n] for k in raw.files}
        text_ids=[]
        for i,d in enumerate(docs):
            old=d['versions'][var]['text'];head,tail=old.split('\n? ')
            q=literal(d);assert tail==d['question']+'\nAnswer:'
            new=head+'\n? '+q+'\nAnswer:';ids=codec.ids(new);end=int(bank['insert_pos'][i]);ref=bank['input_ids'][i,:bank['lengths'][i]]
            assert np.array_equal(ids[:end],ref[:end]) and new.endswith('Answer:')
            if var=='orig':changed+=not np.array_equal(ids,ref)
            if d['frequency']!=1:assert np.array_equal(ids,ref)
            text_ids.append(ids)
        lengths=np.array(list(map(len,text_ids)),dtype=np.int32);bank['lengths']=lengths
        bank['input_ids']=np.full((n,lengths.max()),codec.pad,np.int32)
        for i,ids in enumerate(text_ids):bank['input_ids'][i,:len(ids)]=ids
        temp=root/(filename+'.partial')
        with temp.open('wb') as f:np.savez_compressed(f,**bank)
        temp.replace(root/filename);out[filename]=digest(root/filename)
    assert changed==256
    span_rows=audit_vocab(root,codec)
    dump(root/'diagnostic_manifest.json',dict(scope='calibration only; two input views, exactly the 256 rare questions have a spaced rare template; no opt update or confirmation rows',
        source_sha256={k:source[k] for k in out},files=out,changed_questions=changed,all_rows=n,
        population='absolute first 1024 validation row IDs, all 16 combos; use data_panel.load_panel("calibration",variant,root=directory)',
        source_rare_template=TEMPLATES[-1],revised_rare_template=RARE,token_audit_rows=span_rows))
    print('aligned held-out calibration diagnostic',out,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT.parent/'data_qwen_cue_diagnostic');calibration(ap.parse_args().out)
