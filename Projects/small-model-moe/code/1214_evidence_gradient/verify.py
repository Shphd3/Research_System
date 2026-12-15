"""Independently reconstruct the displayed measurements from raw per-example inner products."""
import csv,json,sys
from collections import Counter
import numpy as np
from panel import OLD,OUT,sha,dump
from pathlib import Path
def csvread(path):
    with path.open() as f:return list(csv.DictReader(f))
def verify(figures):
    tag='const all='
    data=json.JSONDecoder().raw_decode((figures/'overlap.html').read_text().split(tag)[1])[0]
    results=[]
    rel=['author','director','genre','screenwriter']
    counts=np.array([296,284,158,133])
    for card,(model,layer) in zip(data,[('qwen8',28),('qwen8',24),('qwen06',19)]):
        src=OUT/'run1'/model
        root=OUT/'results'/model
        check=json.loads((src/f'L{layer}/checks.json').read_text())
        for cfg in [src/'receipt.json',root/'analysis.json']:
            ledger=json.loads(cfg.read_text())
            assert all(sha(cfg.parent/key)==value for key,value in ledger.get('hashes',ledger.get('checksums')).items())
        assert check['pass'] and check['max_nll_difference']<1e-5 and check['gram_relative_error']<.001
        rows=[json.loads(s) for s in (src/'rows.jsonl').read_text().splitlines()]
        probes=[json.loads(s) for s in (src/'probes.jsonl').read_text().splitlines()]
        assert len(rows)==994 and len(probes)==2446
        lookup={(r['kind'],r['line'],r['changed']):r for r in rows+probes}
        assert len(lookup)==len(rows+probes)
        for task in ['qa','copy']:
            case=lookup[task,241,False];cf=lookup[task,241,True]
            assert case['query']==cf['query']==49 and case['target_id']==12285 and case['distractor_id']==22309
            expected=case['ids'][:]
            left=lookup['qa',241,False]['evidence'];right=lookup['qa',241,False]['distractor']
            assert len(left)==len(right)==3
            for i,j in zip(left,right):expected[i],expected[j]=expected[j],expected[i]
            assert expected==cf['ids'] and case['prompt'].endswith('Answer:')
            assert case['expected_id']==12285 and cf['expected_id']==(22309 if task=='qa' else 12285)
            assert np.allclose(card['case'][task+'0'],[case['other_nll']-case['nll'],cf['other_nll']-cf['nll'],case['nll']])
        for role in ('common_fit','common_eval','tail_fit','tail_eval'):
            for task in ['qa','copy']:
                obs={}
                for row in rows+probes:
                    if row['kind']==task and row['split']==role and row['selected']:
                        ok=(row['gap']>0 if row['expected_id']==row['target_id'] else row['gap']<0)
                        obs.setdefault(row['fact'],[]).append(ok)
                assert set(map(len,obs.values()))=={4}
                assert card['pass'][role+task]==[sum(map(all,obs.values())),len(obs)]
        low=[r for r in rows if r['kind']=='qa' and r['split']=='tail_eval']
        assert len(set(x['fact'] for x in low))==80
        assert len(set(x['group'] for x in low))==40
        assert Counter(x['stratum'] for x in low)==Counter({k:40 for k in rel})
        assert all(len({r['group'] for r in low if r['stratum']==k})==10 for k in rel)
        Gs=dict(np.load(src/f'L{layer}/grams.npz'))
        err=[0.];num=0
        example=lookup['qa',241,False]['gid']
        for bl in ['Q','K','V','QK','QKV']:
            G=sum(Gs[x] for x in bl)
            target=[[x['gid'] for x in low if x['stratum']==k] for k in rel]
            n2=np.array([G[np.ix_(ids,ids)].mean() for ids in target])
            w=n2*counts/(n2@counts)
            for k,wt in zip(rel,w):assert abs(card['weights'][bl+k][2]-wt)<1e-7
            for label,kind,role in [('hot_qa','qa','common_fit'),('hot_copy','copy','common_fit'),('wiki_text','text','common_fit'),('cold_qa_128','qa','tail_fit'),('cold_copy_128','copy','tail_fit')]:
                base=sum([[a['gid'] for a in rows if a['kind']==kind and a['split']==role and a['stratum']==k][:32] for k in rel],[])
                assert len(base)==128
                U,lam,_=np.linalg.svd(G[np.ix_(base,base)],full_matrices=False)
                cross=np.array([G[np.ix_(base,ids)].mean(1) for ids in target])
                proj=np.cumsum((cross@U[:,:32])**2/lam[:32],axis=1)
                for k in [2,4,8,16,32]:
                    values=proj[:,k-1]/n2
                    item=[w@values,*values,lam[:k].sum()/np.trace(G[np.ix_(base,base)])]
                    err.append(float(np.max(np.abs(card['curve'][bl+label+str(k)]-np.array(item)))))
                    num+=1
                if role=='common_fit':
                    projected=np.sum((G[example,base]@U[:,:8])**2/lam[:8])
                    err.append(float(np.max(np.abs(card['one'][bl+label]-np.array([G[example,example],projected,projected/G[example,example]])))))
        assert max(err)<1e-7
        results.append(dict(model=model,layer=layer,n_arms=num,max_abs_error=max(err),status='DONE_EXPLORATORY',
                 common_fit=card['pass']['common_fitqa'],tail_eval=card['pass']['tail_evalqa'],gram_error=check['gram_relative_error'],
                 direct_grad_errors=check['grad_vs_autograd_relative_error_q_k_v']))
    return results
if __name__=='__main__':
    result=verify(Path(sys.argv[1]));print(json.dumps(result,indent=1))
    if len(sys.argv)>2:dump(Path(sys.argv[2]),result)
