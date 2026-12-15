"""Generate training-only counterfactuals for the independent second-hop curriculum."""
import argparse
import json
from pathlib import Path

import numpy as np

from data_audit import run_solver
from data_generate import Codec, digest, dump, render
from data_panel import CODES, ROOT


def main(root):
    manifest=json.loads((root/'data_manifest.json').read_text())
    inputs={name:digest(root/name) for name in ('train.npz','train.jsonl')}
    assert all(manifest['file_sha256'][k]==v for k,v in inputs.items())
    with np.load(root/'train.npz') as archived:
        edited=dict(archived)
    codec=Codec()
    code_to_id=dict(zip(CODES,codec.answers))
    n=len(edited['row_id'])
    coordinates=np.empty((n,2),np.int16)
    other=np.empty(n,np.int16)
    with (root/'train.jsonl').open() as source:
        for i,line in enumerate(source):
            d=json.loads(line)
            orig=d['versions']['orig']
            assert d['split']=='train' and d['row_id']==i==edited['row_id'][i]
            prompt='\n'.join(render(d,'key_edit'))+'\n? '+d['question']+'\nAnswer:'
            f,paths,u,ans,span,_=run_solver(prompt)
            assert f==d['family_id'] and u==d['u'] and ans!=orig['answer']
            assert set(paths)==set(d['choices'])
            enc=codec.tok.encode(prompt,add_special_tokens=False)
            ids=np.asarray(enc.ids,dtype=np.int32)
            assert len(ids)==edited['lengths'][i]
            previous=edited['input_ids'][i,:len(ids)]
            pos=np.flatnonzero(ids!=previous)
            assert len(pos)==2 and np.array_equal(previous[pos],ids[pos[::-1]])
            target_pos=edited['evidence_pos'][i,1]
            assert target_pos in pos and ids[target_pos]==code_to_id[ans]
            assert all(enc.offsets[p][0]<=a and enc.offsets[p][1]==b for p,(a,b) in zip(edited['evidence_pos'][i],span))
            coordinates[i]=pos
            other[i]=pos[pos!=target_pos][0]
            previous[pos]=ids[pos]
            edited['answer_ids'][i]=code_to_id[ans]
            edited['labels'][i]=d['choices'].index(ans)
            edited['global_labels'][i]=CODES.index(ans)
            edited['path_answer_ids'][i]=[code_to_id[v] for v in paths]
    assert i+1==n==16000
    edited.update(edit_pos=coordinates,complementary_edit_pos=other)
    output=root/'train_key_edit.npz'
    temporary=output.with_suffix('.partial')
    with temporary.open('wb') as f:
        np.savez_compressed(f,**edited)
    temporary.replace(output)
    meta=dict(purpose='training-only auxiliary view for conditional second-hop retrieval; high-frequency 16/8 course only',
              source_hashes=inputs,output_file=output.name,output_sha256=digest(output),items=n,
              available_course_rows=int(np.isin(edited['frequency'],[16,8]).sum()),held_out_inputs_read=0,
              evidence_pos='same two token positions as the original dossier; [first hop, second hop]',
              edit_pos='exact absolute Qwen indices of the two swapped values, sorted left to right',
              complementary_edit_pos='the swapped second-hop value which is not this question\'s gold evidence position',
              verification='all 16000 edited serialized prompts independently reparsed and re-tokenized; exact two-token swap; all four paths conflict and first hop and length are preserved')
    dump(root/'training_edit_manifest.json',meta)
    print(json.dumps(meta,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    main(p.parse_args().root)
