"""Prespecified readout variants; final selection deduplicates the underlying source test."""
import re,hashlib,json
from tokenizers import Tokenizer
from b_panels import B,MODEL35,VERS,read,save,validate
def src_key(r):return r.get('source_key',r['id'].split(':readout=')[0].removesuffix(':verdict'))
def main():
    tok=Tokenizer.from_file(str(MODEL35/'tokenizer.json'))
    pool=read(B/'moderate_distance_cases.jsonl')+[r for r in read(B/'expanded_cases.jsonl') if r['corpus']=='OpenThoughts']
    good={src_key(r) for r in read(B/'natural_selected.jsonl')}
    ans=[]
    for r in pool:
        if src_key(r) in good:continue
        opts=r['options'];q=r['orig'].rsplit('\n\n',1)[-1]
        if r['operation']=='rule_entailment':
            m=re.search(r'"([^"]+)"',q)
            if not m:continue
            branches=[('formal','Claim: '+m[1]+'\nEntailed by the facts and rules?\nVerdict:',[' Yes',' No']),('coded','Claim: '+m[1]+'\nChoose P for derivable or Q for unprovable.\nVerdict:',[' P',' Q']),('continuation','Claim: '+m[1]+'\nJudging strictly from the listed rules, the claim is',[' supported',' unsupported'])]
        elif r['operation']=='rule_branch':
            if 'Complete: ' not in q:continue
            pre=q.split('Complete: ')[-1]; full=[pre+v+'.' for v in opts]
            branches=[('explicit_options','Select one entailed conclusion:\nP. '+full[0]+'\nQ. '+full[1]+'\nChoice:',[' P',' Q']),('reverse_options','Select one entailed conclusion:\nP. '+full[1]+'\nQ. '+full[0]+'\nChoice:',[' Q',' P']),('continuation','Apply each rule that matches the stated properties. The resulting fact is: '+pre,opts)]
        else:
            branches=[('formal','For the specified test input, what does the decision procedure return?\nOutput:',[' Yes',' No']),('continuation','Applying the conditions to this input, the required output is',[' YES',' NO']),('coded','This test requires a yes/no judgment. Choose P for yes and Q for no.\nChoice:',[' P',' Q'])]
        for tag,question,alternatives in branches:
            trip=[r[k].rsplit('\n\n',1)[0]+'\n\n'+question for k in VERS]
            audit=validate(trip,alternatives,tok)
            if audit is None:continue
            end=tok.decode(tok.encode(trip[0],add_special_tokens=False).ids[-10:]);terms=set(re.findall(r'[a-z]+|\d+',(' '.join(alternatives)+end).lower()))
            if any(w.lower() in terms for p in r['words'].values() for w in p):continue
            ans.append(dict(r,id=src_key(r)+':readout='+tag,source_key=src_key(r),layout=r['layout']+'_'+tag,audit=audit,options=alternatives,**dict(zip(VERS,trip))))
    save(B/'readout_candidates.jsonl',ans)
if __name__=='__main__':main()
