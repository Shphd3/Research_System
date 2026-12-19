"""Choose frozen SS3 expert pairs from demonstrated final answers only."""
import argparse
import json
import shutil
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sources import HERE, ROOT, check_files, digest, read, save, seal, sha, strict, verify
from ss3_tasks import BATCH, END
from ss_likelihood import expert, normalise

TRANSFER = HERE.parent / 'transfer'
sys.path.insert(0, str(TRANSFER))
from compact import Compact

ARM, CELL = 'cap_cuv_5', 'c1n1'
ARCHIVES = {'ss_tf10': 'ss_d3', 'ss_tf12': 'ss_v3'}
METHODS = ('native_soft', 'native_hard', 'select12', 'select192', 'select_a12', 'select_b12')
EXPOSURES = dict(select12=12, select192=192, select_a12=12, select_b12=12)
NATIVE_KEYS = {('native_soft', 'base'): ('coarse', 'base_'),
               ('native_hard', 'base'): ('hard_coarse', 'hard_base_'),
               ('native_soft', 'corrected'): ('logits', ''),
               ('native_hard', 'corrected'): ('hard_logits', 'hard_')}
MODEL_FILES = ('compact.py', 'factor.py', 'metric_write.py', 'stream_metric.py',
               'product_features.py', 's3_route.py')
BASE_FILES = ('ss_model.py', 'gates.py', 'ss_likelihood.py', 'ss_group.py', 'sources.py',
              'ss_inputs.py', 'ss3_tasks.py', 'ss3_train.py')
GAP_LIMIT, ARCHIVE_NLL_LIMIT = 1e-4, 3e-4
DRAWS, BOOT_SEED = 20000, 7381


def transition_matrix(model):
    bank = model.bank
    basis = normalise(model.pred.weight.detach())
    raw = model.pred(expert(basis, bank.w1[4:], bank.w2[4:]))
    return (raw / raw.std(-1, keepdim=True, unbiased=False).clamp_min(1.)).softmax(-1)


def components(model, prefix, names):
    bank = model.bank
    x = normalise(model.read(prefix))
    words = model.words(names)
    z = normalise(words)
    scaled = 4 * bank.router(z).reshape(-1, 2, 4)
    soft = (2 * scaled / scaled.std(-1, keepdim=True, unbiased=False).clamp_min(2.)).softmax(-1)
    keep = torch.sigmoid(1 + 2 * bank.refine(z))
    first = model.pred(normalise(x + expert(x, bank.w1[:4], bank.w2[:4]))).softmax(-1)
    return first.transpose(0, 1), soft, keep, words


def candidate_coarse(first, keep, matrix):
    """All 16 coarse paths in row-major (a, b) order, before the correction."""
    changed = torch.einsum('nai,bij->nabj', first, matrix)
    gate = keep[:, None, :, None]
    return (gate * first[:, :, None, :] + (1. - gate) * changed).clamp_min(1e-10).log()


def native_coarse(first, keep, matrix, routes):
    f = (routes[:, 0, :, None] * first).sum(1)
    changed = (f[None] @ matrix).transpose(0, 1)
    gate = keep[:, :, None]
    mixture = gate * f[:, None] + (1. - gate) * changed
    return (routes[:, 1, :, None] * mixture).sum(1).clamp_min(1e-10).log()


def choose_routes(example_nll, native):
    """Rows are chronologically ordered demonstrations of one opaque name."""
    assert example_nll.shape == (192, 4, 4) and torch.isfinite(example_nll).all()
    short = example_nll[:12].double().mean(0)
    full = example_nll.double().mean(0)
    a, b = native
    return dict(select12=divmod(int(short.flatten().argmin()), 4),
                select192=divmod(int(full.flatten().argmin()), 4),
                select_a12=(int(short[:, b].argmin()), b),
                select_b12=(a, int(short[a].argmin())))


@torch.no_grad()
def select_name(model, matrix, prefix, names, final_labels):
    """The search receives only reader vectors, opaque names and exposed final labels."""
    first, soft, keep, _ = components(model, prefix, names)
    native = tuple(int(i) for i in soft[0].argmax(-1))
    assert (soft.argmax(-1) == soft[0].argmax(-1)).all()
    candidates = candidate_coarse(first, keep, matrix)
    logits = candidates.reshape(-1, 16)
    y = final_labels.repeat_interleave(16)
    loss = F.cross_entropy(logits, y, reduction='none').reshape(-1, 4, 4)
    return native, choose_routes(loss, native)


def compare_classes(logits, reference):
    assert reference.shape == logits.shape[:1]
    assert ((reference >= 0) & (reference < logits.shape[1])).all()
    best, pred = logits.max(-1)
    gap = best - logits.gather(1, reference[:, None]).squeeze(1)
    wrong = pred != reference
    assert torch.isfinite(gap).all() and (gap <= GAP_LIMIT).all(), 'argmax disagreement outside tolerance'
    return dict(argmax_disagreements=int(wrong.sum()), exact_ties=int((wrong & (gap == 0)).sum()),
                near_ties=int((wrong & (gap > 0)).sum()), max_gap=float(gap.max()))


@torch.no_grad()
def infer_name(model, matrix, prefix, names, selection):
    first, soft, keep, words = components(model, prefix, names)
    chosen = soft.argmax(-1, keepdim=True)
    hard = torch.zeros_like(soft).scatter_(2, chosen, 1.)
    coarse = {'native_soft': native_coarse(first, keep, matrix, soft),
              'native_hard': native_coarse(first, keep, matrix, hard)}
    if selection is not None:
        native, alternatives = selection
        assert (chosen.squeeze(-1) == names.new_tensor(native)).all()
        candidates = candidate_coarse(first, keep, matrix)
        for method, (a, b) in alternatives.items():
            coarse[method] = candidates[:, a, b]
    x = F.normalize(prefix[:, :model.v], dim=1)
    z = F.normalize(words[:, :32], dim=1)
    corr = (model.combine(z, x) @ model.private) @ F.normalize(model.pred.weight[:, :model.h], dim=1).T
    logits = {}
    for method, base in coarse.items():
        logits[method, 'base'] = base
        logits[method, 'corrected'] = ((1. - model.smooth) * base.exp() + model.smooth / base.shape[-1]).log() + corr
    original = model(prefix, names)
    checks = {}
    for key, (original_key, _) in NATIVE_KEYS.items():
        score, ref = logits[key], original[original_key]
        torch.testing.assert_close(score, ref, atol=3e-5, rtol=1e-5)
        checks[original_key] = dict(max_score_error=float((score - ref).abs().max()),
                                    **compare_classes(ref, score.argmax(-1)))
    return logits, checks


def losses_by_path(logits, truth):
    result = {}
    for key, score in logits.items():
        nll = F.cross_entropy(score, truth, reduction='none')
        assert torch.isfinite(nll).all()
        result[key] = score.argmax(-1), nll
    return result


def check_review(logits, scored, review, positions):
    checks = {}
    for key, (_, prefix) in NATIVE_KEYS.items():
        archived_pred = torch.as_tensor(review[prefix + 'pred'][positions]).long()
        archived_nll = torch.as_tensor(review[prefix + 'nll'][positions])
        error = (scored[key][1] - archived_nll).abs()
        assert torch.isfinite(error).all() and (error <= ARCHIVE_NLL_LIMIT).all(), (key, float(error.max()))
        checks[prefix + 'pred'] = dict(max_nll_error=float(error.max()), mean_nll_error=float(error.mean()),
                                      **compare_classes(logits[key], archived_pred))
    return checks


def route_rows(selections, target_names, identity):
    rows = []
    for method, exposures in EXPOSURES.items():
        per_name = []
        for name, (native, alternatives) in selections.items():
            selected = alternatives[method]
            a, b = (int(i != j) for i, j in zip(native, selected, strict=True))
            per_name.append(dict(**identity, method=method, scope='name', name=name,
                                 target=name in target_names, demonstrations_per_name=exposures,
                                 native_id=4 * native[0] + native[1], native_a=native[0], native_b=native[1],
                                 selected_id=4 * selected[0] + selected[1], selected_a=selected[0], selected_b=selected[1],
                                 names_n=1, changed_a=a, changed_b=b, changed_either=a | b,
                                 changed_a_rate=a, changed_b_rate=b, changed_either_rate=a | b))
        rows.extend(per_name)
        for scope, group in [('target_four', [row for row in per_name if row['target']]), ('all_sixteen', per_name)]:
            count = len(group)
            totals = {key: sum(row[key] for row in group) for key in ('changed_a', 'changed_b', 'changed_either')}
            rows.append(dict(**identity, method=method, scope=scope, demonstrations_per_name=exposures,
                             names_n=count, **totals, **{key + '_rate': value / count for key, value in totals.items()}))
    return rows


def score_world(v, item, predictions, review, selections, identity):
    plan, raw = v['test_plan'], v['test_raw']
    truth = v[CELL][plan, raw]
    young = plan >= 4
    target = np.zeros_like(young)
    taught = np.zeros_like(young)
    target[young] = v['target'][plan[young] - 4]
    taught[young] = v['allowed'][plan[young] - 4, raw[young]]
    role = v['role_' + CELL][plan, raw]
    seen, zero = target & taught, target & ~taught
    masks = dict(seen=seen, zero=zero, change=zero & (role == 1), keep=zero & (role == 0))
    assert seen.sum() == 1536 and zero.sum() == 512
    assert masks['change'].sum() == 32 * item['audit']['held_modified']
    np.testing.assert_array_equal(masks['change'] | masks['keep'], zero)
    target_names = set(v['names'][4:][v['target']].tolist())
    assert len(target_names) == 4 and target_names <= selections.keys()
    per_name, contributions = [], []
    for name, (positions, logits, cpu_checks) in predictions.items():
        y = torch.from_numpy(truth[positions]).long()
        scored = losses_by_path(logits, y)
        per_name.append(dict(name=name, n=len(positions), cpu_model=cpu_checks,
                             archive=check_review(logits, scored, review, positions)))
        if name not in target_names:
            continue
        for (method, stage), (pred, nll) in scored.items():
            for group, mask in masks.items():
                use = torch.from_numpy(mask[positions])
                contributions.append(dict(method=method, stage=stage, group=group, n=int(use.sum()),
                                          correct=int(((pred == y) & use).sum()), nll_sum=float(nll[use].double().sum())))
    rows = pd.DataFrame(contributions).groupby(['method', 'stage', 'group'], as_index=False).sum()
    assert len(rows) == len(METHODS) * 2 * len(masks)
    for group, mask in masks.items():
        assert rows.loc[rows.group == group, 'n'].eq(int(mask.sum())).all()
    return rows.assign(**identity), route_rows(selections, target_names, identity), per_name


def load_model(root, record, item, source, source_hash):
    world = item['w']
    assert record['w'] == world and record['mode'] == ARM and record['cell'] == CELL
    assert record['family'] == item['family'] and record['sibling'] == item['sibling']
    assert record['name'] == f'w{world}_{CELL}_{ARM}'
    folder = root / 'train' / record['name']
    path = folder / 'final.pt'
    assert sha(path) == record['sha'] == read(folder / 'metrics.json')['sha']
    cp = torch.load(path, map_location='cpu', weights_only=False)
    cfg = cp['config']
    assert json.loads(json.dumps(cfg, allow_nan=False)) == read(folder / 'config.json')
    assert cp['step'] == cp['data_cursor'] == END == 448 and cp['tokens'] == END * BATCH
    assert cfg['mode'] == ARM and cfg['cell'] == CELL and cfg['data'] == source
    assert cfg['reader'] == item['lector'] and cfg['stream'] == item['train']
    assert cfg['w'] == world and cfg['parent'] == source_hash and cfg['target'] == item['targets'][CELL]
    assert cfg['family'] == item['family'] and cfg['sibling'] == item['sibling']
    assert cfg['seed'] == 100000 + item['family']
    model = Compact(ARM)
    model.load_state_dict(cp['model'], strict=True)
    assert sum(p.numel() for p in model.parameters()) == 74752
    return model.eval().requires_grad_(False), cp['outputs']['review']


@torch.no_grad()
def run_world(root, record, item, source, source_hash):
    model, review = load_model(root, record, item, source, source_hash)
    matrix = transition_matrix(model)
    world = item['w']
    identity = dict(world=world, family=item['family'], sibling=item['sibling'])
    with np.load(ROOT / 'inputs' / source / f'w{world}.npz') as v, \
         np.load(ROOT / 'inputs/ss_reader' / f"w{item['lector']}.npz") as reader:
        train_plan, train_raw = v['train_plan'], v['train_raw']
        train_rows, train_names = v['train_rows'], v['names'][train_plan]
        y = v[CELL][train_plan, train_raw]
        assert train_rows.shape == train_names.shape == y.shape == (END * BATCH,)
        assert digest(train_rows, train_names) == item['train'] and digest(y) == item['targets'][CELL]
        np.testing.assert_array_equal(train_raw, reader['raw'][train_rows])
        names, counts = np.unique(train_names, return_counts=True)
        new = names[counts == 192]
        assert len(new) == 16 and (counts > 192).sum() == 4 and len(names) == 20
        train_prefix = reader['train']
        selections = {}
        for name in new:
            pos = np.flatnonzero(train_names == name)
            assert np.unique(train_raw[pos[:12]]).size == 12
            x = torch.from_numpy(train_prefix[train_rows[pos]])
            assert x.shape == (192, 96)
            selections[int(name)] = select_name(model, matrix, x,
                                                torch.from_numpy(train_names[pos]).long(),
                                                torch.from_numpy(y[pos]).long())

        test_rows, test_names = v['test_rows'], v['names'][v['test_plan']]
        assert test_rows.shape == test_names.shape == (16384,)
        assert digest(test_rows, test_names) == item['test']
        np.testing.assert_array_equal(v['test_raw'], reader['held'][test_rows])
        np.testing.assert_array_equal(np.unique(test_names), names)
        assert np.isin(test_names, new).sum() == 8192
        for _, prefix in NATIVE_KEYS.values():
            assert review[prefix + 'pred'].shape == review[prefix + 'nll'].shape == test_rows.shape
        test_prefix = reader['test']
        predictions = {}
        for name in names.tolist():
            pos = np.flatnonzero(test_names == name)
            x = torch.from_numpy(test_prefix[test_rows[pos]])
            assert x.shape == (len(pos), 96)
            selection = selections[name] if name in selections else None
            logits, errors = infer_name(model, matrix, x, torch.from_numpy(test_names[pos]).long(), selection)
            predictions[name] = pos, logits, errors
        rows, routes, replay = score_world(v, item, predictions, review, selections, identity)
    return rows, routes, dict(**identity, checkpoint=record['sha'], names=replay)


def summarize(worlds, *, draws=DRAWS):
    """Pool four siblings before taking equal-weight family means and paired draws."""
    keys = ['group', 'stage', 'method', 'family']
    groups = worlds.groupby(keys)
    assert groups.size().eq(4).all() and groups.sibling.nunique().eq(4).all()
    families = groups[['n', 'correct', 'nll_sum']].sum().reset_index()
    assert families.n.gt(0).all()
    families['accuracy'] = families.correct / families.n
    families['nll'] = families.nll_sum / families.n
    ids = sorted(families.family.unique())
    idx = np.random.default_rng(BOOT_SEED).integers(len(ids), size=(draws, len(ids)))
    summary, paired = [], []

    def interval(values):
        lo, hi = np.percentile(values[idx].mean(1), [2.5, 97.5])
        return dict(estimate=float(values.mean()), lo=float(lo), hi=float(hi))

    for (group, stage), block in families.groupby(['group', 'stage']):
        by_method = {method: part.sort_values('family') for method, part in block.groupby('method')}
        for method, part in by_method.items():
            assert part.family.tolist() == ids
            for metric in ('accuracy', 'nll'):
                values = part[metric].to_numpy()
                common = dict(group=group, stage=stage, method=method, metric=metric,
                              n=int(part.n.sum()), families=len(ids))
                summary.append(dict(**common, **interval(values)))
                for ref in ('native_hard', 'native_soft'):
                    if method == ref:
                        continue
                    other = by_method[ref]
                    np.testing.assert_array_equal(part[['family', 'n']], other[['family', 'n']])
                    paired.append(dict(**common, ref=ref, **interval(values - other[metric].to_numpy())))
    return families, pd.DataFrame(summary), pd.DataFrame(paired)


def main(tag, name):
    source = ARCHIVES[tag]
    assert name.isidentifier() and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    root = ROOT / tag
    out = ROOT / 'analysis' / name
    out.mkdir(parents=True)
    spec = read(root / 'config.json')
    assert spec['data'] == source
    assets = (tag, 'inputs/' + source, 'inputs/ss_reader')
    strict(['um1217_' + asset.replace('/', '_') for asset in assets], out / 'access.json')
    model_data, data, _ = [verify(asset) for asset in assets]
    hashes = {asset: sha(ROOT / asset / 'manifest.json') for asset in assets}
    source_hash = hashes['inputs/' + source]
    assert spec['digest'] == source_hash
    assert spec['reader'] == data['reader'] == hashes['inputs/ss_reader']
    assert spec['families'] == data['families'] == model_data['families']
    assert spec['kind'] == data['kind'] == model_data['kind'] == 'paired_transfer'
    assert data['steps'] == END and data['batch'] == BATCH
    frozen_sources = {}
    for folder, files in ((TRANSFER, MODEL_FILES), (HERE, BASE_FILES)):
        for filename in files:
            value = sha(folder / filename)
            assert value == spec['source'][filename] == model_data['files']['src/' + filename], filename
            frozen_sources[filename] = value
    records = [record for record in model_data['records'] if record['mode'] == ARM and record['cell'] == CELL]
    by_world = {record['w']: record for record in records}
    assert len(by_world) == len(records) == len(data['records'])
    assert by_world.keys() == {item['w'] for item in data['records']}
    assert {(item['family'], item['sibling']) for item in data['records']} == {
        (family, sibling) for family in data['families'] for sibling in range(4)}
    worlds, routes, replay = [], [], []
    for item in data['records']:
        rows, paths, checks = run_world(root, by_world[item['w']], item, source, source_hash)
        worlds.append(rows)
        routes.extend(paths)
        replay.append(checks)
        print('verified', item['w'], flush=True)
    worlds = pd.concat(worlds, ignore_index=True)
    families, summary, paired = summarize(worlds)
    for filename, table in [('worlds', worlds), ('families', families), ('summary', summary),
                            ('paired', paired), ('routes', pd.DataFrame(routes))]:
        table.to_csv(out / (filename + '.csv'), index=False)
    save(out / 'replay.json', replay)
    shutil.copyfile(__file__, out / 'ss3_reselect.py')
    assert not torch.cuda.is_initialized()
    seal(out, dict(assets=hashes, sources=frozen_sources, archive=tag, data=source, arm=ARM,
                   cell=CELL, step=END, worlds=len(records), device='cpu', exposed=EXPOSURES,
                   archived_nll_limit=ARCHIVE_NLL_LIMIT, argmax_gap_limit=GAP_LIMIT,
                   draws=DRAWS, seed=BOOT_SEED, estimator='pool siblings, then pair and resample equal-weight families'))
    check_files(out, read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag', choices=ARCHIVES)
    cli.add_argument('name')
    args = cli.parse_args()
    main(args.tag, args.name)
