"""Relabel E01 next-token tasks while keeping the native model and data immutable."""
import hashlib
import json
import os
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer

HERE = Path(__file__).parent.resolve()
SRC = HERE.parent / "1210_common_tail_attention_overlap"
BASE = Path("/data/250010109/MoE_Router/experiments")
OLD = BASE / "1210_common_tail_attention_overlap"
OUT = Path(os.environ.get('EVIDENCE_OUT', str(BASE/'1214_evidence_gradient')))
CONFIG = json.loads((SRC/'config.json').read_text())
MANIFEST = json.loads((OLD/'panel/manifest.json').read_text())
words = set("the of an a was is are by from on in to it at as his her their and with for or that which its be had has who were".split())

def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def dump(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def records(model):
    tokenizer_json=Path(CONFIG['tokenizer'])/'tokenizer.json'
    assert sha(tokenizer_json)==MANIFEST['tokenizer_sha256']==CONFIG['tokenizer_sha256']
    panel=OLD/'panel/panel.jsonl'
    assert sha(panel)==MANIFEST['panel_sha256']
    selection=OLD/'models'/model/'common_selection.json'
    rec=json.loads((selection.parent/'receipt.json').read_text())
    assert sha(selection)==rec['common_selection_sha256'] and rec['panel_sha256']==sha(panel)
    chosen=json.loads(selection.read_text())['facts']
    raw=[json.loads(t) for t in panel.read_text().splitlines()]
    fields=('common_fit','common_eval','tail_fit','tail_eval')
    doc=[{x[t]['page_id'] for x in raw if x['split']==s for t in ('target','competitor')} for s in fields]
    assert len(set.union(*doc))==sum(map(len,doc))
    tok=Tokenizer.from_file(str(tokenizer_json))
    def enc(s):
        return tok.encode(s,add_special_tokens=False)
    bank=[]; tests=[]; drops=[]
    for j,r in enumerate(raw):
        t,d=r['target'],r['competitor']
        a,b=t['answer'],d['answer']
        sel=r['split'].startswith('tail') or r['fact'] in chosen[r['split']]
        fwd=r['evidence'][0]<r['distractor'][0]
        order=(t,d) if fwd else (d,t)
        def context(change):
            lines=[]
            for item in order:
                lo,hi=item['span']
                s=item['sentence']
                assert s[lo:hi]==item['answer']
                if change:
                    s=s[:lo]+(b if item is t else a)+s[hi:]
                lines.append(s)
            return 'Passages:\n'+'\n'.join(lines)+'\n\nQuestion: '
        p=context(False); cf=context(True)
        assert r['prompt']==p+t['question']+'\nAnswer:'
        orig=enc(r['prompt'])
        assert orig.ids==r['ids']
        data={k:r[k] for k in ['group','fact','stratum','split','order']}
        data.update(line=j+1,selected=sel,hot=r['split'].startswith('common'),
                    subject=t['subject'],answer=a,other=b,pop=t['popularity'],
                    page=t['page_id'],otherpage=d['page_id'],
                    literal=t['subject'].casefold() in t['sentence'].casefold(),
                    both_literal=all(o['subject'].casefold() in o['sentence'].casefold() for o in (t,d)),
                    equal_span=len(r['evidence'])==len(r['distractor']),
                    plain_answer=tok.decode([r['target_id']]),alt=tok.decode([r['distractor_id']]))
        for kind,question in [('qa',t['question']),('copy','Copy this exactly: '+a)]:
            if kind=='copy' and not sel:continue
            for changed,ctx in [(False,p),(True,cf)]:
                text=ctx+question+'\nAnswer:'
                ids=enc(text).ids
                for phrase,label in [(a,r['target_id']),(b,r['distractor_id'])]:
                    complete=enc(text+' '+phrase).ids
                    assert complete[:len(ids)+1]==ids+[label]
                if kind=='qa' and not changed:assert ids==r['ids']
                if not changed:
                    plain=ids
                ex=dict(data,kind=kind,changed=changed,ids=ids,query=len(ids)-1,
                        target_id=r['target_id'],distractor_id=r['distractor_id'],
                        evidence=r['evidence'] if kind=='qa' and not changed else [0],
                        distractor=r['distractor'] if kind=='qa' and not changed else [0],
                        equal_query=len(plain)==len(ids),prompt=text)
                # target_id is always the original candidate for computing the signed gap.
                # A swapped question expects the competing first token.
                ex['expected_id']=r['distractor_id'] if kind=='qa' and changed else r['target_id']
                if sel and not changed and (kind=='qa' or r['split'].endswith('fit') or r['fact']=='4037342'):
                    bank.append(ex)
                else:
                    tests.append(ex)
        if not (sel and r['split']=='common_fit'):continue
        start=len('Passages:\n')+(0 if fwd else len(d['sentence'])+1)
        # A real sentence prefix, before its own answer appears. Do not use question scaffolds.
        candidates=[i for i,(lo,hi) in enumerate(orig.offsets)
                    if start+1<lo and hi<=start+t['span'][0]
                    and r['prompt'][lo:hi].strip().lower() in words
                    and r['prompt'][lo:hi].startswith(' ')]
        if not candidates:
            drops.append(data['line'])
            continue
        idx=candidates[-1]
        bank.append(dict(data,kind='text',changed=False,ids=r['ids'][:idx],query=idx-1,
                         target_id=r['ids'][idx],expected_id=r['ids'][idx],distractor_id=0,
                         evidence=[0],distractor=[0],equal_query=True,
                         prompt=tok.decode(r['ids'][:idx]),plain_answer=tok.decode([r['ids'][idx]]),alt=''))
    priorities=[('qa','common_fit'),('qa','tail_fit'),('qa','tail_eval'),
                ('qa','common_eval'),('copy','common_fit'),('copy','tail_fit'),
                ('text','common_fit'),('copy','tail_eval')]
    bank.sort(key=lambda e:priorities.index((e['kind'],e['split'])))
    for i,x in enumerate(bank):x['gid']=i
    for x in tests:x['gid']=-1
    assert len({(x['line'],x['kind'],x['changed']) for x in bank+tests})==len(bank)+len(tests)
    desc=dict(hashes={'panel':sha(panel),'selection':sha(selection),'tokenizer':sha(tokenizer_json)},
              pages=[len(z) for z in doc],n_grad=len(bank),n_forward=len(tests),
              gradient_cells=Counter(z['kind']+'_'+z['split'] for z in bank),text_excluded=drops,
              max_length=max(len(z['ids']) for z in bank+tests))
    return bank,tests,desc

if __name__=='__main__':
    for model in ['qwen06','qwen8']:
        bank,tests,desc=records(model)
        print(model,desc,flush=True)
        print([(e['line'],e['plain_answer'],e['alt'],e['query'],e['kind']) for e in bank if e['fact']=='4037342'])
