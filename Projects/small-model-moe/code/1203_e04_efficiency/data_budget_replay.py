"""Verify development-selected amplitude and its independent held-out rescue for each operating point."""
from collections import Counter
import numpy as np

from data_audit import sha_file
from data_control_sources import OUTPUT,RUN,read_json,write_json,write_rows


ARMS=('shared','oracle','gate','random_oracle','random_gate','readout')
SEEDS=(17,29,43)
LEVELS=(1.,.75,.5,.25,0.)


def floats(array,reference):
    return float((array.astype(np.float64)-reference.astype(np.float64)).mean())


def budgets(seed):
    q=RUN/'results/qwen';fit=q/f'fit_{seed}';exp=q/f'budget_{seed}';hold=q/f'confirm_{seed}'
    choice=read_json(exp/'choices.json');result=read_json(exp/'result.json');seal=read_json(q/'selection.json');course=read_json(q/'qualified_courses.json')['seeds'][str(seed)]
    assert seed==choice['seed']==result['seed'] and choice['selection_sha']==sha_file(q/'selection.json') and choice['course_sha']==course['sha256'] and result['choices_sha']==sha_file(exp/'choices.json')
    actual_points={600}|{v['first_unconstrained_step'] for v in seal['seeds'][str(seed)]['arms'].values() if v['first_unconstrained_step'] is not None}
    timeline=read_json(fit/'timeline.json')
    flag=any(max(p['wiki_dev_delta'][a] for a in ARMS)>.04 for p in timeline)
    assert flag==choice['relevant']==result['applied'] and set(map(int,choice['points']))==(actual_points if flag else set())
    all_results={(int(r['step']),r['arm'],r['variant'],int(r['family'])):r for r in result['paired']};replayed=[]
    for sk,point in choice['points'].items():
        s=int(sk);dep=exp/f'step_{s:03}';observed=hold/f'step_{s:03}'
        with np.load(fit/f'step_{s:03}'/'wiki_dev.npz') as d:
            values={a:{1.:floats(d[a],d['frozen_native']),0.:floats(d['course'],d['frozen_native'])} for a in ARMS}
            assert d['frozen_native'].shape==(288,192)
        alternates={a for a in ARMS if values[a][1.]>.04}
        if alternates:
            with np.load(dep/'wiki_dev_amplitudes.npz') as w:
                assert w['frozen_native'].shape==(288,192)
                for a in alternates:
                    for amp in (.75,.5,.25):values[a][amp]=floats(w[f'{a}__a{round(100*amp):03}'],w['frozen_native'])
        selected={}
        for a in ARMS:
            selected[a]=next((x for x in LEVELS if x in values[a] and values[a][x]<=.04),None)
            assert selected[a]==point['alphas'][a]
            assert all(np.isclose(value,point['dev_deltas'][a][str(k)],atol=1e-7) for k,value in values[a].items())
        with np.load(observed/'wiki_test.npz') as z:
            assert z['course'].shape==(72,192);test={a:floats(z['course' if v==0 else a],z['frozen_native']) for a,v in selected.items() if v in (0.,1.)}
        mid=[a for a,x in selected.items() if x in (.25,.5,.75)]
        if mid:
            with np.load(dep/'wiki_test_amplitudes.npz') as z:
                assert z['frozen_native'].shape==(72,192)
                for a in mid:test[a]=floats(z[f'{a}__a{round(100*selected[a]):03}'],z['frozen_native'])
        for a,x in selected.items():
            if x is None:continue
            path=observed if x in (0.,1.) else dep;prefix='test_d0_' if x in (0.,1.) else 'test_';arm='course' if x==0 else a
            for typ,first,second in [('key','orig','key_edit'),('strict_irrel','matched_ctrl_orig','matched_ctrl_edit')]:
                with np.load(path/(prefix+first+'.npz')) as o,np.load(path/(prefix+second+'.npz')) as k:
                    assert np.array_equal(o['row_id'],np.arange(4096)) and np.array_equal(o['row_id'],k['row_id'])
                    assert np.all(o['answer_ids']!=k['answer_ids']) if typ=='key' else np.array_equal(o['answer_ids'],k['answer_ids'])
                    both=(o[arm+'__pred4']==o['answer_ids'])&(k[arm+'__pred4']==k['answer_ids'])
                    for f in range(4):
                        mask=(o['family_id']==f)&(o['frequency']==1);r=all_results.pop((s,a,typ,f));correct=int(both[mask].sum())
                        assert int(mask.sum())==int(r['n'])==256 and correct==r['both'] and np.isclose(values[a][x],r['dev_wiki'],atol=1e-7) and np.isclose(test[a],r['test_wiki'],atol=1e-7)
                        assert r['within_confirmation_budget']==(test[a]<=.05)
                        replayed.append(dict(seed=seed,step=s,arm=a,alpha=x,edit=typ,family=f,n=int(mask.sum()),both=correct,wiki_dev=values[a][x],wiki_confirm=test[a]))
    assert not all_results
    return replayed


def main():
    result=[r for s in SEEDS for r in budgets(s)]
    write_rows(OUTPUT/'retention_amplitude_recount.csv',result)
    write_json(OUTPUT/'retention_amplitude_replay.json',dict(formal_seeds=list(SEEDS),family_rows=len(result),all_seals_verified=True,observations_by_seed=dict(Counter(r['seed'] for r in result)),
        selection='Full 55296-token independent development set chooses largest permitted residual gain, before 13824-token confirmation. Same heldout dossiers used for original/key and exact unrelated pairs.'))
    print('Reproduced',len(result),'development-selected and independently confirmed amplitude/family totals.')


if __name__=='__main__':main()
