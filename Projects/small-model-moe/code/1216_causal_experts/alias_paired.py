"""Same-world comparisons across the two matched readout cohorts and across rule complexity."""
from util import ROOT,HERE,json,np,save,seal,sha,shutil
from real_results import verify,dump
from badge_deltas import sample_weights,delta_ci
import csv,sys


def gather(tag,kind):
    cfg=json.load(open(HERE/'recipes'/(tag+'.json')))
    arms=sum(cfg['queues'],[])
    trials=cfg['worlds']
    assert trials==list(range(111,119))
    d=ROOT/f'{tag}_{kind}_eval_results'
    verify(d)
    assert sha(d/(tag+'.json'))==sha(HERE/'recipes'/(tag+'.json'))
    worlds={(int(r['world']),r['arm']):r for r in csv.DictReader(open(d/'worlds.csv'))}
    assert len(worlds)==len(arms)*len(trials)
    order=[]
    for w in trials:
        m=json.load(open(ROOT/f'{tag}_{kind}{w}_eval_alias'/'manifest.json'))
        assert m['world']==w and m['condition']==kind and m['data']==sha(ROOT/f'corpus_alias_{kind}{w}'/'manifest.json')
        assert m['shared']['updates']==1024*cfg.get('epochs',1)
        order.append((m['data'],m['shared']['stream_sha256'],m['shared']['trunk_sha256']))
    assert all(len({r[i] for r in order})==8 for i in range(3))
    scores={}
    for i,a in enumerate(arms):
        vals=[worlds[w,a]for w in trials]
        assert all(int(v['seed'])==w+2000 for v,w in zip(vals,trials))
        for k in ('regular','head','tail','shared','specific','head_specific','nll','tail_nll',
                  'assignment','parent_assignment','move','swap_child','no_child','flat',
                  'dev_tail_512','dev_tail_1024','sibling_retained','seconds'):
            if vals[0].get(k):scores[i,k]=np.array([float(v[k]) for v in vals])
    return dict(order=order,data=scores,arms=arms,tag=tag,manifest=sha(d/'manifest.json'))


def effect(diff,scheme):
    assert len(diff)==8 and np.isfinite(diff).all()
    lo,hi=delta_ci(diff,scheme)
    return dict(delta=diff.mean(),lo=lo,hi=hi,positive=int((diff>0).sum()),
                negative=int((diff<0).sum()),worlds=json.dumps(diff.tolist()),
                better=int(lo>0 and (diff>0).sum()>=6),lower=int(hi<0 and (diff<0).sum()>=6))


def collect(x,y):
    scheme=sample_weights()
    pairs=[]
    for i in range(len(x['arms'])):
        for j in range(len(y['arms'])):
            for (idx,key),a in x['data'].items():
                if i!=idx or (j,key) not in y['data']:continue
                b=y['data'][j,key]
                pairs.append(dict(left=x['tag'],i=i,right=y['tag'],j=j,key=key,
                                  mean_left=a.mean(),mean_right=b.mean(),**effect(a-b,scheme)))
    return pairs


def run(which):
    scheme=sample_weights()
    if which=='cluster':
        a=gather('s40','cluster')
        b=gather('s38','cluster')
        assert a['order']==b['order']
        assert set(a['arms']).isdisjoint(b['arms'])
        comparisons=collect(a,b)
    else:
        assert which=='nested'
        a=gather('s48','nested')
        b=gather('s49','single')
        assert all(x[-1]==y[-1] for x,y in zip(a['order'],b['order']))
        for w in range(111,119):
            p=ROOT/f'corpus_alias_nested{w}'
            q=ROOT/f'corpus_alias_single{w}'
            for name in ('train','dev','eval'):
                assert sha(p/(name+'_meta.npy'))==sha(q/(name+'_meta.npy'))
                assert np.array_equal(np.load(p/(name+'.npy'))[:,:34],np.load(q/(name+'.npy'))[:,:34])
        comparisons=[]
        for i in range(len(b['arms'])):
            for j in range(len(b['arms'])):
                if i==j:continue
                u,v=[a['arms'].index(b['arms'][k]) for k in (i,j)]
                for key in ('tail','head','regular','tail_nll','nll'):
                    first=a['data'][u,key]-a['data'][v,key]
                    ctrl=b['data'][i,key]-b['data'][j,key]
                    comparisons.append(dict(i=u,j=v,single_i=i,single_j=j,key=key,
                                            nested=first.mean(),single=ctrl.mean(),**effect(first-ctrl,scheme)))
    dest=ROOT/(which+'_paired')
    dest.mkdir();shutil.copy(__file__,dest)
    dump(dest/'comparisons.csv',comparisons)
    save(dest/'evidence.json',{v['tag']:{k:y for k,y in v.items() if k!='data'} for v in (a,b)})
    seal(dest,dict(contrast=which,worlds=8,uncertainty='all ordered paired 8^8 draws grouped by multiplicity'))


if __name__=='__main__':run(sys.argv[1])

