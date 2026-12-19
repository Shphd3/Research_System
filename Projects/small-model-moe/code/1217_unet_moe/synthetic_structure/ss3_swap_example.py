"""Re-export the exact same development sentence with every frozen exchange."""
import argparse
import math
import shutil

from sources import HERE,ROOT,PROJECT,read,save,seal,sha,check_files,np


def collect():
    demo = ROOT/'analysis/p9_example'
    swaps = ROOT/'analysis/p9_swap'
    m = read(swaps/'manifest.json')
    for path in (demo,swaps):
        check_files(path,read(path/'manifest.json')['files'])
    before = read(demo/'example.json')
    w = before['world']
    target = before['target']
    assert w==360010 and target['index']==8320
    assert m['arm']=='cap_cuv_5' and m['cell']=='c1n1' and m['step']==448
    names = PROJECT/'inputs/balanced82401'
    assert sha(names/'vocab.json')==read(names/'manifest.json')['files']['vocab.json']
    vocab = read(names/'vocab.json')[55:71]
    with np.load(swaps/f'w{w}.npz') as z:
        v = {k:z[k] for k in z.files}
    i, = np.flatnonzero(v['index']==target['index'])
    assert target['plan_index']==int(v['alias'][i])
    assert [target[k] for k in ('argument','intermediate','gold')]==[vocab[v[k][i]] for k in ('x','z','y')]
    p,g = int(v['p'][i]),int(v['g'][i])
    sources = []
    for j,name in enumerate([target['opaque_name'],*v['old']]):
        f = v['feed'][i,j]
        sources.append(dict(index=j,name=int(name),kind='self' if j==0 else 'old',
                            same_parent=None if not j else bool(p==v['old_p'][j-1]),
                            route_cosine=None if not j else float(v['cosine'][i,j-1]),
                            confidence_matched_wrong=None if not j else bool(v['matched'][i,j-1]),
                            predicted=vocab[f.argmax()],probability_of_intermediate=float(f[v['z'][i]]),
                            feed_distribution=f.tolist()))
    functions = [dict(index=0,name=target['opaque_name'],kind='self')]
    for j,name in enumerate(v['new']):
        functions.append(dict(index=1+j,name=int(name),kind='new',same_parent=bool(p==v['donor_p'][j]),
                              same_function=bool(g==v['donor_g'][j]),demonstrated=bool(v['seen'][i,j]),
                              native_gate_mass=float(v['donor_beta'][j])))
    outcomes = []
    for s in sources:
        row = []
        for t in functions:
            a,b = s['index'],t['index']
            entry = {}
            for label in ('base','final'):
                nll = float(v[label+'_nll'][i,a,b])
                entry[label] = dict(prediction=vocab[v[label+'_pred'][i,a,b]],
                                    gold_probability=math.exp(-nll),gold_nll=nll)
            row.append(entry)
        outcomes.append(row)
    own, = [j for j in functions if j['index'] and j['name']==target['opaque_name']]
    assert all(abs(row[0]['final']['gold_nll']-row[own['index']]['final']['gold_nll'])<1e-5 for row in outcomes)
    replay, = [row for row in read(swaps/'replay.json') if row['w']==w]
    return dict(world=w,test_index=target['index'],stored_row=int(i),selection=before['selection'],
                note='Same case as the prior development illustration. Its older serial_cap probabilities differ from this cap_cuv_5 intervention after review.',
                model=m['arm'],cell=m['cell'],step=m['step'],target=target,vocabulary=vocab,
                review_replay=replay,source=sha(swaps/'manifest.json'),example=sha(demo/'manifest.json'),
                revision_mass=float(v['beta'][i]),route_first=v['route'][i,:4].tolist(),
                route_second=v['route'][i,4:].tolist(),frozen_correction=v['correction'][i].tolist(),
                sources=sources,conditions=functions,outcomes=outcomes,
                lookup='outcomes[source index][condition index]. The original prediction is [0][0].',
                interpretation='Each candidate feed and conditional rule was evaluated with the original bypass, total revision probability and final correction. Donor metadata is for scoring only.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    dst = ROOT/'analysis/p9_swap_case'
    record = collect()
    if args.verify:
        assert record==read(dst/'example.json')
        check_files(dst,read(dst/'manifest.json')['files'])
        print('verified',record['world'],record['test_index'],len(record['sources'])*len(record['conditions']))
    else:
        dst.mkdir()
        save(dst/'example.json',record)
        shutil.copyfile(HERE/'ss3_swap_example.py',dst/'ss3_swap_example.py')
        seal(dst,dict(world=record['world'],stored_row=record['stored_row'],source=record['source']))

