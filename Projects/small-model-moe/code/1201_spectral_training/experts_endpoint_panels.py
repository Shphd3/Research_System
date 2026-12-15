"""Combine the two independently audited hints on identical synthetic instances."""
import hashlib
import json
import numpy as np
from tokenizers import Tokenizer
from data_panel import ROOT, TOKENIZER

def main():
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    manifest={}
    colors=('red','blue','green','black')
    for split in ('train','val','test'):
        source=ROOT/f'{split}_oracle.npz'
        with np.load(source) as z:panel=dict(z)
        texts=(ROOT/f'{split}.jsonl').read_text().splitlines()
        prompts=[]
        for i,line in enumerate(texts):
            obj=json.loads(line)
            assert obj['gold']['base_id']==panel['base_id'][i] and obj['prompt'].endswith(' =')
            instruction=obj['prompt'][:-2]
            endpoint=instruction+f" end {panel['end'][i]}"
            assert tokenizer.encode(endpoint+' =',add_special_tokens=False).ids==panel['input_ids'][i].tolist()
            combined=endpoint+' family '+colors[panel['family'][i]]+' ='
            ids=tokenizer.encode(combined,add_special_tokens=False).ids
            complete=tokenizer.encode(combined+' '+obj['answer'],add_special_tokens=False).ids
            assert complete==ids+[int(panel['labels'][i])]
            prompts.append(ids)
        panel['input_ids']=np.array(prompts,np.int32)
        delta=panel['input_ids'].shape[1]-panel['lengths']
        panel['lengths']+=delta
        panel['distance']+=delta
        dest=ROOT/f'{split}_oracle_hint.npz'
        np.savez(dest,**panel)
        manifest[split]={'examples':len(texts),'tokens_per_input':panel['input_ids'].shape[1],
            'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
            'source_oracle_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'format':'... end {z} family {code} =','answer_single_token_verified':True}
    (ROOT/'endpoint_hint_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
