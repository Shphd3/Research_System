"""Recover the sealed E102 endpoints just after the eighth injection round."""
import argparse
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

import e102_train as train


u, e99 = train.u, train.e99


def replay_schedule(parent, pilot):
    assert parent == 'e99base'
    return (8, (0, 8), (0, 8)) if pilot else (train.MIX, (0, 64, 128, 256, train.MIX), (0, train.MIX))


def compare_array(actual, expected):
    """Compare aligned arrays elementwise, including the stored bits of numeric values."""
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape, (a.shape, b.shape)
    same_dtype = a.dtype == b.dtype
    if same_dtype:
        def bytes_per_element(value):
            return np.ascontiguousarray(value).view(np.uint8).reshape(*value.shape, value.dtype.itemsize)
        differs = (bytes_per_element(a) != bytes_per_element(b)).any(axis=-1)
    else:
        differs = a != b
    locations = np.flatnonzero(differs)
    first = list(np.unravel_index(locations[0], a.shape)) if locations.size else None
    maximum = None
    if a.dtype.kind in 'biuf' and b.dtype.kind in 'biuf' and a.size:
        assert np.isfinite(a).all() and np.isfinite(b).all()
        maximum = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
    return dict(exact=same_dtype and not locations.size, compared=int(a.size), mismatches=int(locations.size),
                first_index=None if first is None else [int(i) for i in first], max_abs=maximum,
                replay_dtype=str(a.dtype), source_dtype=str(b.dtype))


def compare_updates(actual, expected, stop):
    assert actual.keys() == expected.keys() == {'columns', 'steps', 'count', 'lr', 'rows'}
    np.testing.assert_array_equal(actual['columns'], expected['columns'])
    np.testing.assert_array_equal(actual['steps'], np.arange(train.START + 1, train.START + stop + 1))
    np.testing.assert_array_equal(actual['steps'], expected['steps'][:stop])
    assert len(expected['steps']) == train.END
    columns = actual['columns'].tolist()
    assert actual['rows'].shape == (stop, len(columns))
    assert expected['rows'].shape == (train.END, len(columns))
    fields = {key: compare_array(actual[key], expected[key][:stop]) for key in ('steps', 'count', 'lr')}
    rows = {name: compare_array(a, b) for name, a, b in zip(
        columns, actual['rows'].T, expected['rows'][:stop].T, strict=True)}
    differing = [entry['first_index'][0] for entry in (*fields.values(), *rows.values())
                 if entry['first_index'] is not None]
    first = min(differing) if differing else None
    return dict(exact=all(entry['exact'] for entry in (*fields.values(), *rows.values())),
                compared_rows=stop, first_differing_row=first,
                first_differing_step=None if first is None else int(actual['steps'][first]),
                fields=fields, columns=rows)


def compare_eval(actual, expected):
    assert actual.keys() == expected.keys()
    fields = {name: compare_array(value, expected[name]) for name, value in actual.items()}
    return dict(exact=all(value['exact'] for value in fields.values()), fields=fields)


def compare_world(replay, source, plan, source_settings):
    stop, fact_steps, dev_steps = plan
    updates = compare_updates(train.read_npz(replay / 'updates.npz'), train.read_npz(source / 'updates.npz'), stop)
    evaluations, replay_only = {}, []
    for kind, points, source_key in (('facts', fact_steps, 'binding_local_steps'),
                                     ('dev', dev_steps, 'natural_dev_local_steps')):
        for local in points:
            coordinate = train.coordinate(local)[0] if kind == 'dev' else local
            filename = f'{kind}_{coordinate}.npz'
            actual = train.read_npz(replay / filename)
            assert int(actual['step']) == train.coordinate(local)[0]
            if local in source_settings[source_key]:
                expected = train.read_npz(source / filename)
                evaluations[filename] = compare_eval(actual, expected)
            else:
                replay_only.append(filename)
    return dict(exact=updates['exact'] and all(item['exact'] for item in evaluations.values()),
                updates=updates, evaluations=evaluations, replay_only=replay_only)


def same_binding(left, right):
    return (left['manifest_sha256'], left['files']) == (right['manifest_sha256'], right['files'])


def open_source(root, facts_root):
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    checked, source = e99.open_seal(root, tuple(manifest['files']), expected=digest)
    assert checked == manifest and manifest['kind'] == 'v5_e102_train'
    settings = u.read(root / 'settings.json')
    finish = u.read(root / 'finish.json')
    assert settings == manifest['settings'] and finish == manifest['finish']
    assert settings['parent'] == 'e99base' and settings['facts'] == facts_root.name and not settings['pilot']
    assert settings['start'] == train.START and settings['lr'] == train.LR
    assert settings['worlds'] == settings['nll_candidate_order'] == list(train.WORLDS)
    _, fact_steps, dev_steps = train.schedule(settings['parent'], False)
    assert settings['binding_local_steps'] == list(fact_steps) and settings['natural_dev_local_steps'] == list(dev_steps)
    cfg = u.read(root / 'config.json')
    names = tuple(manifest['sources']['facts']['files'])
    _, facts = e99.open_seal(facts_root, names, expected=manifest['sources']['facts']['manifest_sha256'])
    assert same_binding(facts, manifest['sources']['facts'])
    parent_path = root.parent / settings['parent']
    names = tuple(manifest['sources']['parent']['files'])
    meta, base = e99.open_seal(parent_path, names, expected=manifest['sources']['parent']['manifest_sha256'])
    assert same_binding(base, manifest['sources']['parent'])
    spec = meta['settings']['fork']
    assert meta['kind'] == 'v5_e99_fork_train' and spec['rule'] == 'shared'
    assert cfg == u.read(parent_path / 'config.json')
    step, tokens = train.coordinate(train.END)
    for world in train.WORLDS:
        record = u.read(root / world / 'finish.json')
        assert record == finish['worlds'][world] and record['world'] == world and record['spec'] == spec
        assert u.read(root / world / 'config.json') == cfg
        assert record['updates'] == train.END and record['reload']['exact']
        assert record['checkpoints']['final.pt'] == dict(step=step, tokens=tokens, sha256=source['files'][f'{world}/final.pt'])
        for name in ('updates.npz', *(f'facts_{i}.npz' for i in fact_steps),
                     *(f'dev_{train.coordinate(i)[0]}.npz' for i in dev_steps)):
            assert f'{world}/{name}' in source['files']
    assert source['files']['final.pt'] == source['files']['Y/final.pt']
    return manifest, source, cfg, spec, facts


def common_oracle(facts_root):
    """Identify the sealed common suffix without replaying a single suffix update."""
    with np.load(facts_root / 'facts.npz', allow_pickle=False) as arrays:
        cut = int(arrays['mix_rows'])
        assert cut == train.MIX * train.facts.BATCH
        common = arrays['natural_rows'][cut:]
        x, y = arrays['train_rows'][:, cut:]
        assert len(common) == train.facts.REVIEW_STEPS * train.facts.BATCH
        np.testing.assert_array_equal(x, common)
        np.testing.assert_array_equal(y, common)
        rows = arrays['train_source_row'][cut:]
        index = arrays['train_index'][cut:]
    return dict(facts_file='facts.npz', local_update_span=[train.MIX, train.END],
                absolute_update_span=[train.START + train.MIX, train.START + train.END],
                stream_row_span=[cut, cut + len(common)], source_row_span=[int(rows[0]), int(rows[-1]) + 1],
                documents=len(common), sha256=u.digest(common, rows, index),
                hash_fields=['natural_rows', 'train_source_row', 'train_index'], replayed_updates=0)


def run(tag, source_tag, facts_tag, pilot):
    assert all(name.isidentifier() for name in (tag, source_tag, facts_tag))
    home = u.ROOT / 'analysis'
    out, root, facts_root = (home / name for name in (tag, source_tag, facts_tag))
    assert not out.exists(), out
    original, source, cfg, spec, facts = open_source(root, facts_root)
    parent = original['settings']['parent']
    plan = replay_schedule(parent, pilot)
    stop = plan[0]
    step, tokens = train.coordinate(stop)
    oracle = common_oracle(facts_root)
    original_seal = u.seal

    def seal_replay(folder, metadata):
        assert folder == out
        assert u.read(out / 'config.json') == cfg
        assert metadata['kind'] == ('v5_e102_pilot' if pilot else 'v5_e102_train')
        for name, binding in metadata['sources'].items():
            assert same_binding(binding, original['sources'][name]), name
        assert same_binding(metadata['sources']['facts'], facts)
        reports = {world: compare_world(out / world, root / world, plan, original['settings'])
                   for world in train.WORLDS}
        exact = all(report['exact'] for report in reports.values())
        checkpoints = {}
        for world in train.WORLDS:
            info = metadata['finish']['worlds'][world]
            assert info['updates'] == stop and info['spec'] == spec
            assert info['reload'] == dict(step=step, tokens=tokens, data_cursor=step, exact=True, logits_batch='next_train')
            checkpoints[world] = info['checkpoints']['final.pt']
            assert checkpoints[world] == dict(step=step, tokens=tokens, sha256=u.sha(out / world / 'final.pt'))
        assert u.sha(out / 'final.pt') == checkpoints['Y']['sha256']
        u.save(out / 'comparisons.json', dict(exact_replay=exact, worlds=reports, source_software={
            name: original['settings'][name] for name in ('torch', 'numpy', 'cuda')}, replay_software={
            name: metadata['settings'][name] for name in ('torch', 'numpy', 'cuda')}))
        u.save(out / 'common_oracle.json', oracle)
        code = dict(metadata['code'])
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e107_restore.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        for name, digest in code.items():
            path = Path(name)
            assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
        e99.check_binding(source)
        settings = dict(metadata['settings'], command=sys.orig_argv, source=source_tag, replay_updates=stop,
                        absolute_stop=step, exact_replay=exact, common_oracle='common_oracle.json')
        finish = dict(metadata['finish'], exact_replay=exact, replay_updates=stop, absolute_stop=step,
                      common_oracle='common_oracle.json', comparisons='comparisons.json', world_checkpoints=checkpoints)
        u.save(out / 'settings.json', settings)
        u.save(out / 'finish.json', finish)
        enriched = dict(metadata, kind='v5_e107_restore_pilot' if pilot else 'v5_e107_restore',
                        settings=settings, finish=finish, code=code, exact_replay=exact,
                        sources=dict(metadata['sources'], e102_source=source))
        original_seal(folder, enriched)
        print(out.name, 'exact_replay', exact, 'local_updates', stop, 'absolute_step', step, flush=True)

    with patch.object(train, 'schedule', replay_schedule), patch.object(u, 'seal', seal_replay):
        return train.run(tag, parent, facts_tag, pilot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--source', required=True)
    parser.add_argument('--facts', required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.source, args.facts, args.pilot)


if __name__ == '__main__':
    main()
