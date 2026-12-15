"""Re-evaluate additional certified candidates then compose final source-deduplicated panel."""
import sys,hashlib,re,json
from collections import defaultdict
from itertools import zip_longest
import pandas as pd
from b_natural import screen,natural
from b_panels import B,read,save
from b_model import Reader
from b_preregister_readouts import src_key

def pair_key(row):
    if row['corpus']=='ProofWriter':
        # A and B surface forms and reverse order share one upstream question.
        problem=row['id'].split(':',1)[0]
        return ('ProofWriter',problem),('ProofWriter',problem)
    # The earlier release-derived families all came from metadata shard 11.
    # Every condition has one canonical test input block. Entire block counts,
    # so a multistring or matrix test case remains a single published sample.
    shard=row['source_file'] if row['source_file'].endswith('.parquet') else 'train-00011-of-00012.parquet'
    problem=('OpenThoughts',shard,int(row['source_row']))
    instances=row.get('exact_original_instances')
    if not instances:
        def extract(prompt):
            for prefix in ('Test instance (one case):\n','Instance under review:\n'):
                if prefix in prompt:return prompt.rsplit(prefix,1)[-1].split('\n\n',1)[0]
            raise ValueError(row['id'])
        instances=[extract(row[k]) for k in ('orig','flip_premise','irrelevant_ctrl')]
    pair=tuple(sorted(' '.join(x.split()) for x in instances[:2]))
    assert pair[0]!=pair[1],row['id']
    return problem,problem+pair

def finalize(rd,names):
    all_good=read(B/'natural_selected_extent.jsonl')
    all_scores=[pd.read_csv(B/'natural_screen_initial.csv'),pd.read_csv(B/'natural_screen_extension.csv')]
    for name in names:
        all_good+=read(B/(name+'_passing.jsonl'))
        all_scores.append(pd.read_csv(B/(name+'_screen.csv')))
    pd.concat(all_scores,ignore_index=True).to_csv(B/'natural_screen.csv',index=False)
    unique={}
    aliases=[]
    for r in all_good:
        problem,pair=pair_key(r)
        if pair in unique:
            aliases.append(dict(id=r['id'],kept=unique[pair]['id'],same_source_problem=list(problem),unordered_key=list(pair)))
        else:
            unique[pair]=dict(r,canonical_source_problem=list(problem),canonical_unordered_pair=list(pair))
    save(B/'natural_pair_aliases.jsonl',aliases)
    pool=defaultdict(lambda:defaultdict(list))
    for r in unique.values():pool[r['corpus']][r['family']].append(r)
    def rank(r):return hashlib.sha256(src_key(r).encode()).hexdigest()
    bycorpus=[]
    for domain in ('ProofWriter','OpenThoughts'):
        families=pool[domain];bundle=zip_longest(*[sorted(families[f],key=rank) for f in sorted(families)])
        bycorpus.append([r for group in bundle for r in group if r])
    chosen=[r for g in zip_longest(*bycorpus) for r in g if r][:30]
    print('unique qualified',len(unique),'selected',len(chosen),flush=True)
    assert len({tuple(r['canonical_unordered_pair']) for r in chosen})==len(chosen)
    brief=dict(measured_prompt_versions=len(pd.concat(all_scores)),passing_prompt_versions=int(pd.concat(all_scores).qualified.sum()),qualified_unique_unordered_pairs=len(unique),selected_pairs=len(chosen),selected_source_problems=len({tuple(r['canonical_source_problem']) for r in chosen}),selected_families=len({r['family'] for r in chosen}),by_corpus={c:dict(pairs=sum(r['corpus']==c for r in chosen),source_problems=len({tuple(r['canonical_source_problem']) for r in chosen if r['corpus']==c})) for c in ('ProofWriter','OpenThoughts')})
    (B/'natural_unique_audit.json').write_text(json.dumps(brief,indent=2))
    save(B/'natural_selected.jsonl',chosen)
    natural(rd,chosen,final=True)

if __name__=='__main__':
    rd=Reader('qwen35');cmd=sys.argv[1]
    if cmd=='finalize':finalize(rd,sys.argv[2:])
    else:
        rows=read(B/sys.argv[2]);rows.sort(key=lambda r:len(r['orig']))
        screen(rd,rows,only_save=cmd)
