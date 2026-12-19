"""Independent checks of conditional coactivation and six-pair risk on held-out text.

No models are trained here. Bootstrap draws condition on the fitted dictionaries,
LM seeds and fixed held-out token margins. Use only the original N11a release.
"""
from collections import defaultdict
import csv
import sys

from universal import HERE, ROOT, np, read, save, seal, sha, shutil
from text_verify import masks

N_DOCUMENTS = 1024
SPAN = 256
N = N_DOCUMENTS * SPAN
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
ARCHITECTURES = ['ph_heads', 'ph_heads_gg']
COMPARE = [
    ('cluster', 'token'), ('cluster', 'cluster_wrong'), ('cluster', 'cluster_same_word'),
    ('additive', 'within_token'), ('additive', 'token'), ('additive', 'cluster'),
    ('nested', 'additive'), ('nested', 'shuffled'),
    ('cluster', 'native'), ('nested', 'native'), ('additive', 'native'),
    ('additive', 'fine'), ('additive', 'common'), ('common', 'fine'),
    ('common', 'token'), ('fine', 'token'),
]


def write(path, records):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def estimate(num, den, weights):
    """Average the aligned numerator and denominator arrays over four fits first."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    assert num.shape == den.shape and num.ndim == 2 and num.shape[1] == weights.shape[1]
    assert (den.sum(1) > 0).all()
    draws = (weights @ num.mean(0)) / (weights @ den.mean(0))
    assert np.isfinite(draws).all()
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(mean=num.sum()/den.sum(), lo=lo, hi=hi, per_fit=' '.join(
        f'{z:.9g}' for z in num.sum(1) / den.sum(1)))


def by_document(x):
    assert x.shape == (N,)
    return x.reshape(N_DOCUMENTS, SPAN).sum(axis=1, dtype=np.float64)


def check_incidence(z, d, token):
    """Re-derive the eligible edges, parent scores, support and directional coverage."""
    cf, cg = z['cf'], z['cg']
    ids, parents = z['fine_id'], z['common_id']
    for side, eligible, count, wanted, flip in [
        ('F', ids, cf, 2, 1), ('G', parents, cg, 4, -1)
    ]:
        pool = [j for j, v in enumerate(count) if v >= 64]
        pool.sort(key=lambda j: int(count[j]) * flip)
        assert eligible.tolist() == pool[:len(pool)//wanted]
        with np.load(d / side / 'usage.npz') as m:
            seen = z['eval_f' if side == 'F' else 'eval_g']
            np.testing.assert_array_equal(m['count'][eligible], seen)
    idx, wrong = z['parent'], z['wrong']
    nf, ng = len(ids), len(parents)
    true, null = z['observed'], z['expected']
    assert true.shape == null.shape == (nf, ng)
    assert np.all(true >= 0) and np.all(null >= 0)
    assert (true <= cf[ids, None]).all() and (true <= cg[parents][None, :]).all()
    for j in range(nf):
        candidates = np.flatnonzero(cg[parents] >= 2*cf[ids[j]])
        if len(candidates) < 2:
            assert idx[j] == wrong[j] == -1
            continue
        pp = (true[j]-null[j]) / np.sqrt(32+null[j])
        assert idx[j] == candidates[np.argmax(pp[candidates])]
        decoys = candidates[candidates != idx[j]]
        gaps = np.abs(cg[parents[decoys]] - cg[parents[idx[j]]])
        assert wrong[j] == decoys[np.argmin(gaps)]
    base = np.flatnonzero(idx >= 0)
    f, g, both = z['eval_f'][base], z['eval_g'][idx[base]], z['eval_joint'][base]
    e = z['eval_expected'][base]
    assert (both <= f).all() and (both <= g).all()
    assert sum(f) == z['doc_f'].sum() and sum(both) == z['doc_hit'].sum()
    np.testing.assert_allclose(e.sum(), z['doc_null'].sum(), atol=1.e-7)
    assert (z['doc_covered'] <= z['doc_hit']).all()
    assert (z['doc_covered'] <= SPAN).all()
    assert (z['doc_hit'] <= z['doc_f']).all()
    if not base.size:
        return dict(linked=0, eligible=nf, ndirectional=0, overnull=0, overhalf=0,
                    g_examples=0, f_exposures=0, joint=0, expected=0., covered_positions=0)
    strong = (both * 2 >= f) & (both * 4 <= g) & (both > e)
    k = int(z['example_id'])
    row, col = z['example_f'], z['example_g']
    assert z['eval_f'][k] == len(row) and z['eval_g'][idx[k]] == len(col)
    assert z['eval_joint'][k] == len(np.intersect1d(row, col))
    ft = np.bincount(token[row], minlength=8192)
    gt = np.bincount(token[col], minlength=8192)
    expected = np.sum(ft*gt / np.maximum(1, np.bincount(token, minlength=8192)))
    np.testing.assert_allclose(z['eval_expected'][k], expected, atol=1.e-7)
    return dict(linked=len(f), eligible=nf, ndirectional=int(strong.sum()),
                overnull=int((both > e).sum()), overhalf=int(((f > 0) & (both*2 >= f)).sum()),
                g_examples=int((g > 0).sum()), f_exposures=int(f.sum()), joint=int(both.sum()),
                expected=float(e.sum()), covered_positions=int(z['doc_covered'].sum()))


def check_partition(z, token, picks):
    groups, fake = z['group'], z['fake']
    w = z['additive'][:len(groups)]
    assert np.array_equal(groups, np.argmin(w, 1))
    loc = len(z['fine_id'])
    for lo, hi in ((0, loc), (loc, len(groups))):
        for j in range(lo, hi, 16):
            k = min(j + 16, hi)
            np.testing.assert_array_equal(np.sort(groups[j:k]), np.sort(fake[j:k]))
    for label, arr in [(groups, z['prototype']), (fake, z['placebo'])]:
        for pair in range(6):
            ix = np.flatnonzero(label == pair)
            if len(ix) > 1:
                ref = (w[ix].sum(0) - w[ix]) / (len(ix) - 1.)
                np.testing.assert_allclose(arr[ix], ref, atol=1.e-10)
            else:
                assert not arr[ix].any()
    perm = z['rotation']
    row = np.arange(N)
    assert np.array_equal(np.sort(perm), row)
    assert np.array_equal(token[perm], token)
    assert np.array_equal(picks['within_token'], picks['additive'][perm])
    assert np.array_equal(perm == row, np.bincount(token)[token] == 1)
    picks['cluster_same_word'] = picks['cluster'][perm]
    return perm


def examples(z, c, models, token, loss, tags, routes):
    """Choose by DEV only, then take first EVAL occurrence in each context."""
    if 'example_id' not in z:
        return []
    key = int(z['example_id'])
    parent = int(z['parent'][key])
    f, g = z['example_f'], z['example_g']
    both = np.intersect1d(f, g)
    apart = np.setdiff1d(f, g)
    rows = []
    for cond, item in [('both', both), ('fine_only', apart)]:
        if not len(item):
            continue
        i = int(item[0])
        rows.append(dict(**c, condition=cond, fine=int(z['fine_id'][key]),
                         common=int(z['common_id'][parent]), count=len(item),
                         doc=i//SPAN, prefix_end=i%SPAN, input_id=int(token[i]),
                         target=int(tags[i]), lm=models, six_nll=loss[i].tolist(),
                         choice={k:int(routes[k][i]) for k in ['fine', 'common', 'additive',
                                                             'nested', 'cluster', 'native']}))
    return rows



def geometry(z, cell, d, paths):
    """Decoder neighborhoods are chosen without the six-pair outcome labels."""
    import torch
    rows = []
    off = 0
    for level, key in [('F','fine_id'),('G','common_id')]:
        net = d/level/'final.pt'
        met = d/level/'metrics.json'
        paths.extend([net, met])
        assert sha(net) == read(met)['checkpoint']
        ck = torch.load(net,map_location='cpu',weights_only=False)
        assert ck['config']['provenance']['hook'] == level and ck['config']['seed'] == cell['sae_seed']
        ids = z[key]
        matrix = ck['model']['decoder'].numpy()[ids].astype(np.float64)
        norms = np.linalg.norm(matrix, axis=1)
        assert (norms > 0).all() and len(matrix) > 8
        matrix /= norms[:,None]
        gram = matrix @ matrix.T
        np.fill_diagonal(gram,-np.inf)
        near = np.argsort(-gram,axis=1,kind='stable')[:,:8]
        labels = z['group'][off:off+len(ids)]
        truth = (labels[:,None] == labels[near]).mean()
        off += len(ids)
        rng = np.random.default_rng(8181 + 100*off + cell['sae_seed'] + cell['lm_seed'])
        randomized = np.empty((999,len(ids)), dtype=np.int16)
        for start in range(0, len(ids), 16):
            tags = labels[start:start+16]
            order = np.argsort(rng.random((999,len(tags))),axis=1)
            randomized[:,start:start+16] = tags[order]
        null = (randomized[:,:,None] == randomized[:,near]).mean(axis=(1,2))
        lower,upper = np.quantile(null,[.025,.975])
        rows.append(dict(**cell,level=level,n=len(ids),neighbors=8,observed=truth,
                         null=null.mean(),excess=truth-null.mean(),q025=lower,q975=upper,
                         upper_tail=(1+(null>=truth).sum())/1000,
                         above=bool(truth>upper)))
    return rows

def main(tag='n11a', destination=None):
    base = ROOT/'remote'/tag
    result = base/'results'
    assert (result/'DONE').is_file()
    release = base/'release'
    cfg = read(release/(tag+'.json'))
    assert cfg['offline'] == 'route_sae'
    assert cfg['worlds'] == [2841,2842] and cfg['dict_seeds'] == [61,62]
    assert cfg['items']['eval'] == cfg['items']['dev'] == N_DOCUMENTS
    assert {item['lm'] for item in cfg['models']} == set(ARCHITECTURES)
    assert sha(release/'nested_probe.py') == sha(HERE/'nested_probe.py')
    assets = ROOT/'inputs/dclm'
    data = read(assets/'manifest.json')
    for name in ['dev.npy','eval.npy','groups.npy','dev_index.npy','eval_index.npy','train_index.npy']:
        assert data['files'][name] == sha(assets/name)
    for field in ['tokens','text']:
        records = [np.load(assets/(name+'_index.npy'))[:n][field] for name,n in cfg['items'].items()]
        assert len(set(map(bytes,np.concatenate(records)))) == sum(cfg['items'].values())
    eval_rows = np.load(assets/'eval.npy',mmap_mode='r')[:N_DOCUMENTS]
    dev_rows = np.load(assets/'dev.npy',mmap_mode='r')[:N_DOCUMENTS]
    token = eval_rows[:,:-1].reshape(-1).astype(np.int64)
    target = eval_rows[:,1:].reshape(-1).astype(np.int64)
    mask = masks(eval_rows, np.load(assets/'groups.npy'))
    cells = []
    selected = []
    neighborhood = []
    raw = defaultdict(list)
    proof = {}
    paths = []
    for item in cfg['models']:
        name = item['label']
        home = result/'train'/name
        paths.extend([home/'source.json', home/'finish.json', home/'observed.npz'])
        source = read(home/'source.json')
        assert source['model'] == item
        assert source['lm_sha'] == read(home/'finish.json')['unchanged']
        with np.load(home/'observed.npz') as o:
            loss = o['eval_losses'].astype(np.float64)
            native = o['eval_native']
            assert loss.shape == (N,6) and np.isfinite(loss).all()
            assert np.array_equal(o['eval_token'],token) and np.array_equal(o['eval_target'],target)
            assert np.array_equal(o['dev_token'],dev_rows[:,:-1].reshape(-1))
            for bucket in ['all','tail_first','tail_seen','common']:
                assert np.array_equal(mask[bucket].reshape(-1),o['eval_'+bucket])
        for seed in cfg['dict_seeds']:
            d = home / f's{seed}'
            cell = dict(model=item['lm'], lm_seed=item['root_seed'], sae_seed=seed)
            paths.extend([d/'nested_fit.json',d/'nested_fit.npz',d/'routes.npz',d/'evaluation.json',
                          d/'F'/'usage.npz',d/'G'/'usage.npz'])
            info = read(d/'nested_fit.json')
            assert info['seed'] == seed and info['span'] == SPAN and info['ridge'] == 32
            assert info['dev'] == info['eval'] == N
            r = read(d/'evaluation.json')
            assert [tuple(p) for p in r['pairs']] == PAIRS
            with np.load(d/'routes.npz') as a:
                picks = dict(a)
            with np.load(d/'nested_fit.npz') as archive:
                z = dict(archive)
            assert np.array_equal(picks['native'], native)
            assert np.array_equal(picks['oracle'],loss.argmin(1))
            perm = check_partition(z,token,picks)
            det = check_incidence(z,d,token)
            assert det['linked'] == info['linked']
            assert np.bincount(z['group'],minlength=6).tolist() == info['cluster_counts']
            neighborhood.extend(geometry(z,cell,d,paths))
            selected.extend(examples(z,cell,name,token,loss,target,picks))
            cross = (perm//SPAN != np.arange(N)//SPAN)
            cells.append(dict(**cell,**det, cluster_hist=' '.join(map(str,info['cluster_counts'])),
                              cross_doc=int(cross.sum()), changed=int(np.count_nonzero(
                                  picks['nested'] != picks['additive']))))
            key = item['lm']
            raw[key,'cooc','coverage'].append(z['doc_covered'])
            for field in ['doc_f','doc_hit','doc_null']:
                raw[key,'cooc',field].append(z[field])
            ix = np.arange(N)
            for label, choices in picks.items():
                assert (choices < 6).all() and choices.shape == (N,)
                nll = loss[ix,choices]
                if label != 'cluster_same_word':
                    np.testing.assert_allclose(nll.mean(),r['results'][label]['loss'],atol=1.e-10)
                for bucket in ['all','tail_first','tail_seen','common','cross_doc']:
                    sub = cross if bucket == 'cross_doc' else mask[bucket].reshape(-1)
                    raw[key,bucket,label].append(by_document(nll * sub))
            for bucket in ['all','tail_first','tail_seen','common','cross_doc']:
                sub = cross if bucket == 'cross_doc' else mask[bucket].reshape(-1)
                raw[key,bucket,'den'].append(by_document(sub))
            print('checked',name,seed,det['linked'],det['ndirectional'],flush=True)
    assert len(cells) == 8
    assert len({(c['lm_seed'], c['sae_seed'], c['model']) for c in cells}) == 8
    for path in paths:
        proof[str(path.relative_to(result))] = sha(path)
    if (result/'manifest.json').is_file():
        recorded = read(result/'manifest.json')['files']
        assert all(recorded[k] == h for k,h in proof.items())
    weights = np.random.default_rng(788371).multinomial(N_DOCUMENTS,[1/N_DOCUMENTS]*N_DOCUMENTS,
                                                        size=2000).astype(np.float64)
    raw = {k:np.stack(v) for k,v in raw.items()}
    contrast = []
    coverage = []
    verdicts = []
    for name in ARCHITECTURES:
        if raw[name,'cooc','doc_f'].sum() == 0:
            raise ValueError(f'No eligible links in {name}. Report insufficient support.')
        numerators = []
        for bucket in ['all','tail_first','tail_seen','common','cross_doc']:
            den = raw[name,bucket,'den']
            assert den.shape == (4,N_DOCUMENTS) and np.array_equal(den[0],den[1:].mean(0))
            for left,right in COMPARE:
                if bucket=='cross_doc' and right not in ['within_token','cluster_same_word']:
                    continue
                a, b = raw[name,bucket,left], raw[name,bucket,right]
                numerators.append((bucket,left,right,a,b,den))
        # Batched matrix products preserve paired draws for every contrast.
        a = np.stack([(l-r).mean(0) for _,_,_,l,r,_ in numerators]).T
        b = np.stack([w.mean(0) for _,_,_,_,_,w in numerators]).T
        ratios = (weights@a)/(weights@b)
        assert np.isfinite(ratios).all()
        for j,(bucket,left,right,a,b,den) in enumerate(numerators):
            lo,hi = np.quantile(ratios[:,j],[.025,.975])
            perfit = (a-b).sum(1)/den.sum(1)
            contrast.append(dict(model=name,bucket=bucket,left=left,right=right,
                         delta=(a-b).sum()/den.sum(),lo=lo,hi=hi,n=int(den[0].sum()),
                         left_nll=a.sum()/den.sum(),right_nll=b.sum()/den.sum(),
                         fits_lower=int((perfit<0).sum()),
                         perfit=' '.join(f'{v:.9g}' for v in perfit)))
        hit = raw[name,'cooc','doc_hit']
        base_null = raw[name,'cooc','doc_null']
        exposure = raw[name,'cooc','doc_f']
        for label, num, den in [
            ('observed',hit,exposure), ('same_input_expected',base_null,exposure),
            ('excess',hit-base_null,exposure),
            ('position_coverage',raw[name,'cooc','coverage'],np.full_like(exposure,SPAN))]:
            row = estimate(num,den,weights)
            coverage.append(dict(model=name,metric=label,n_exposures=int(den.sum()),**row))
        extra = next(c for c in coverage if c['model']==name and c['metric']=='excess')
        def wins(left,right):
            c, = [a for a in contrast if a['model']==name and a['bucket']=='all'
                  and a['left']==left and a['right']==right]
            return bool(c['hi']<0.)
        verdicts.append(dict(model=name,
            cluster=all([wins('cluster','token'),wins('cluster','cluster_wrong'),
                         wins('additive','within_token')]),
            containment=bool(extra['lo']>0),
            conditional=bool(extra['lo']>0 and wins('nested','additive') and wins('nested','shuffled')),
            cluster_beats_native=wins('cluster','native'), nested_beats_native=wins('nested','native')))
    dest = ROOT/'analysis'/(destination or tag+'_nested')
    dest.mkdir()
    write(dest/'cells.csv',cells)
    write(dest/'paired.csv',contrast)
    write(dest/'coverage.csv',coverage)
    write(dest/'neighbors.csv',neighborhood)
    save(dest/'verdicts.json',verdicts)
    save(dest/'examples.json',selected)
    save(dest/'dependencies.json',proof)
    np.savez_compressed(dest/'document_sums.npz',**{'-'.join(k):v for k,v in raw.items()})
    shutil.copyfile(HERE/'nested_audit.py',dest/'nested_audit.py')
    shutil.copyfile(release/'nested_probe.py',dest/'nested_probe.py')
    seal(dest,dict(stage=tag,release=sha(release/'code.sha256'),source=str(result),
                   conditions='DEV selected, EVAL measured. Four fixed fits per architecture. '
                              '2,000 paired draws of documents, same-token margins fixed.',
                   rows=N_DOCUMENTS,positions=N,buckets={k:int(v.sum()) for k,v in mask.items()}))
    print(verdicts)


if __name__ == '__main__':
    main(*sys.argv[1:])

