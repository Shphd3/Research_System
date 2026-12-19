"""Audit the native fallback bounds and render Figure 29 from sealed runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


STEM = '29_native'
ORIGIN = Path('analysis/v10u8/manifest.json')
PREVIOUS = Path('analysis/v10u7evalr/manifest.json')
CORPUS = Path('inputs/dclm_extra/manifest.json')
CORPUS_SHA = '6a097a169e9eddc83bc9049de8e84eb97f8552f131e337cfdb4fe0a5f013d46b'
MODELS = ('v10u7d1r', 'v10u7d2', 'v10u7d3', 'v10u7d4')
STAGES = ('mix', 'final')
BUCKETS = ('all', 'common', 'tail', 'tail_first', 'tail_seen', 'tail_linked', 'tail_separate')
A, B = 'lx0s7', 'jfs7'
PAIR = f'{A}:{B}'
ORACLE = ('oracle2_nondeployable', 'native')
FALLBACK = ('raw_PSBM_joint_or_native', 'raw_PSBM_joint_ab')
LOSS_KEYS = ('native', *(f'{arm}_{stage}' for stage in STAGES for arm in (A, B)))
FIELDS = ('native', 'a', 'b', 'oracle2', 'oracle3')
STATS = ('n_models', 'n_models_negative', 'n', 'point', 'lower', 'upper', 'valid_draws', 'draws')
EFFECT_KEYS = ('policy', 'reference', 'stage', 'bucket')
LINES = slice(256098, 256610)
TEST = slice(1280, 1792)
CAPTURE_SHAPE = (1792, 256)
EXAMPLE_LINE = 256339
EXAMPLES = ((88, 621, 'ond', 'tail_first'), (126, 2911, ' lower', 'tail_separate'),
            (185, 621, 'ond', 'tail_linked'))
TARGET_ID, TARGET_TEXT = 6859, ' league'
TABLES = ('example', 'bounds', 'effects', 'hashes')
TARGETS = (*(f'{STEM}.{ext}' for ext in ('svg', 'pdf', 'png')),
           *(f'{STEM}_{table}.csv' for table in TABLES))


class Sources:
    def __init__(self, root):
        self.root = root
        self.hashes = []

    def record(self, relative, digest, expected):
        if expected is not None:
            assert digest == expected, relative
        self.hashes.append(dict(file=relative.as_posix(), sha256=digest))

    def manifest(self, relative, expected=None):
        raw = (self.root / relative).read_bytes()
        self.record(relative, sha256(raw).hexdigest(), expected)
        return json.loads(raw)

    def linked_manifest(self, relative, binding):
        assert (self.root / binding['path']).resolve() == (self.root / relative).resolve(), relative
        return self.manifest(relative, binding['sha256'])

    def member(self, parent_manifest, manifest, name):
        relative = parent_manifest.parent / name
        path = self.root / relative
        digest = sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024**2), b''):
                digest.update(block)
        self.record(relative, digest.hexdigest(), manifest['files'][name])
        return path


def load_capture(sources, tag, binding, lines, index):
    path = Path('analysis') / tag / 'manifest.json'
    manifest = sources.linked_manifest(path, binding)
    assert manifest['kind'] == 'v5_v12_capture', tag
    assert manifest['files']['documents.npz'] == binding['documents_sha256'], tag
    with np.load(sources.member(path, manifest, 'documents.npz'), allow_pickle=False) as docs:
        for name, expected in (('line', lines), ('index', index)):
            values = docs[name]
            assert values.shape == (CAPTURE_SHAPE[0],) and values.dtype == expected.dtype, (tag, name)
            np.testing.assert_array_equal(values[TEST], expected, err_msg=f'{tag}/{name}')
        masks = {}
        for bucket in BUCKETS:
            mask = docs[bucket]
            assert mask.shape == CAPTURE_SHAPE and mask.dtype == np.bool_, (tag, bucket)
            masks[bucket] = mask[TEST]
    losses = {}
    for key in LOSS_KEYS:
        values = np.load(sources.member(path, manifest, f'loss_{key}.npy'), mmap_mode='r', allow_pickle=False)
        assert values.shape == CAPTURE_SHAPE and values.dtype == np.float32, (tag, key)
        assert np.isfinite(values[TEST]).all(), (tag, key)
        losses[key] = values[TEST]
    return masks, losses


def document_totals(losses, masks):
    """Return [model, stage, measure, document, bucket] sums before pooling."""
    models = []
    for loss in losses.values():
        native = loss['native']
        stages = []
        for stage in STAGES:
            a, b = (loss[f'{arm}_{stage}'] for arm in (A, B))
            best = np.minimum(a, b)
            values = (native, a, b, best, np.minimum(best, native), best > native)
            stages.append(np.stack([
                np.stack([value.sum(axis=-1, dtype=np.float64, where=masks[key]) for key in BUCKETS], axis=-1)
                for value in values
            ]))
        models.append(np.stack(stages))
    return np.stack(models)


def bounds_table(models, totals, counts):
    per_model = totals.sum(axis=-2)
    n = counts.sum(axis=0)
    assert (n > 0).all()
    rows = []
    for model, size, sums in [*((model, 1, values) for model, values in zip(models, per_model, strict=True)),
                              ('pooled', len(models), per_model.sum(axis=0))]:
        means = sums / (size * n)
        for s, stage in enumerate(STAGES):
            for k, bucket in enumerate(BUCKETS):
                native, a, b, oracle2, oracle3, both_worse = means[s, :, k]
                rows.append(dict(pair=PAIR, model=model, n_models=size, stage=stage, bucket=bucket,
                                 n=int(n[k]), model_token_count=size * int(n[k]),
                                 native_nll=native, a_nll=a, b_nll=b, oracle2_nll=oracle2, oracle3_nll=oracle3,
                                 both_worse_fraction=both_worse, a_minus_native=a - native, b_minus_native=b - native,
                                 oracle2_minus_native=oracle2 - native, oracle3_minus_native=oracle3 - native))
    return pd.DataFrame(rows)


def oracle_estimates(totals, counts, *, seed, draws):
    from nat_report import bootstrap

    delta = totals[:, :, FIELDS.index('oracle2')] - totals[:, :, FIELDS.index('native')]
    keys = ((stage, bucket) for stage in STAGES for bucket in BUCKETS)
    return pd.DataFrame([dict(stage=stage, bucket=bucket, **stat)
                         for (stage, bucket), stat in zip(keys, bootstrap(delta.transpose(0, 2, 1, 3), counts,
                                                                        seed=seed, draws=draws), strict=True)])


def verify_effects(paired, estimates):
    rows = paired.loc[paired['pair'].eq(PAIR), ['pair', *EFFECT_KEYS, *STATS]]
    selected = rows.set_index(list(EFFECT_KEYS))
    keys = pd.MultiIndex.from_tuples([
        (policy, reference, stage, bucket) for policy, reference in (ORACLE, FALLBACK)
        for stage in STAGES for bucket in BUCKETS
    ], names=EFFECT_KEYS)
    effects = selected.loc[keys].reset_index()
    assert len(effects) == len(keys), 'Duplicate paired effect'
    sealed = effects.iloc[:len(estimates)].set_index(['stage', 'bucket'])
    computed = estimates.set_index(['stage', 'bucket']).loc[sealed.index]
    for column in STATS:
        if column in ('point', 'lower', 'upper'):
            np.testing.assert_allclose(sealed[column], computed[column], atol=1e-8, rtol=0,
                                       equal_nan=False, err_msg=column)
        else:
            np.testing.assert_array_equal(sealed[column], computed[column], err_msg=column)
    return effects[['pair', *EFFECT_KEYS, *STATS]]


def example_tokens(words, masks, row, tokenizer):
    for position, expected_id, expected_text, bucket in EXAMPLES:
        input_id, target_id = map(int, words[position:position + 2])
        assert (input_id, target_id) == (expected_id, TARGET_ID), position
        input_text, target_text = (tokenizer.decode([code], skip_special_tokens=False) for code in (input_id, target_id))
        assert (input_text, target_text) == (expected_text, TARGET_TEXT), position
        seen = bool((words[:position + 1] == target_id).any())
        linked = bool(((words[:position] == input_id) & (words[1:position + 1] == target_id)).any())
        observed = 'tail_linked' if linked else 'tail_separate' if seen else 'tail_first'
        assert observed == bucket, position
        active = {key for key in BUCKETS if masks[key][row, position]}
        expected_masks = {'all', 'tail', bucket}
        if seen:
            expected_masks.add('tail_seen')
        assert active == expected_masks, (position, active)
        cue = input_text.strip()
        if input_text == 'ond':
            prefix = words[position - 4:position + 1].tolist()
            assert tokenizer.decode(prefix, skip_special_tokens=False).endswith('diamond'), position
            cue = 'diamond'
        yield dict(line=EXAMPLE_LINE, input_position=position, target_position=position + 1, bucket=bucket,
                   input_id=input_id, input_token=input_text, target_id=target_id, target_token=target_text,
                   display_cue=cue)


def example_table(words, masks, losses, tokenizer):
    row = EXAMPLE_LINE - LINES.start
    records = []
    for meta in example_tokens(words, masks, row, tokenizer):
        position = meta['input_position']
        values = np.array([[loss[key][row, position] for key in LOSS_KEYS] for loss in losses.values()], dtype=np.float64)
        columns = [f'{key}_nll' for key in LOSS_KEYS]
        for model, measured in zip(losses, values, strict=True):
            records.append(dict(**meta, model=model, n_models=1, **dict(zip(columns, measured, strict=True))))
        records.append(dict(**meta, model='pooled', n_models=len(losses),
                            **dict(zip(columns, values.mean(axis=0), strict=True))))
    return pd.DataFrame(records)


def load_sources(root):
    from tokenizers import Tokenizer

    sources = Sources(root)
    origin = sources.manifest(ORIGIN)
    previous = sources.linked_manifest(PREVIOUS, origin['previous'])
    assert (origin['kind'], previous['kind']) == ('v5_v12_origin', 'v5_v12_route')
    assert origin['sources'] == previous['sources'] and previous['sources'].keys() == set(MODELS)
    corpus = sources.manifest(CORPUS, CORPUS_SHA)
    train, index = (np.load(sources.member(CORPUS, corpus, name), mmap_mode='r', allow_pickle=False)
                    for name in ('train.npy', 'train_index.npy'))
    tokenizer = Tokenizer.from_file(str(sources.member(CORPUS, corpus, 'tokenizer.json')))
    lines = np.arange(LINES.start, LINES.stop)
    words, index = train[LINES], index[LINES]
    assert words.shape == (len(lines), CAPTURE_SHAPE[1] + 1) and words.dtype == np.uint16
    losses = {}
    for tag in MODELS:
        masks, loss = load_capture(sources, tag, previous['sources'][tag], lines, index)
        if not losses:
            shared = masks
            assert shared['all'].all()
        else:
            for bucket in BUCKETS:
                np.testing.assert_array_equal(masks[bucket], shared[bucket], err_msg=f'{tag}/{bucket}')
        losses[tag] = loss
    paired = pd.read_csv(sources.member(ORIGIN, origin, 'paired.csv'), float_precision='round_trip')
    counts = np.stack([shared[key].sum(axis=-1) for key in BUCKETS], axis=-1)
    totals = document_totals(losses, shared)
    bootstrap = origin['settings']['bootstrap']
    effects = verify_effects(paired, oracle_estimates(totals, counts, seed=bootstrap['seed'], draws=bootstrap['draws']))
    example = example_table(words[EXAMPLE_LINE - LINES.start], shared, losses, tokenizer)
    return dict(example=example, bounds=bounds_table(MODELS, totals, counts), effects=effects,
                hashes=pd.DataFrame(sources.hashes))


def plot(example, effects):
    from meeting_figures import (BLUE, GRID, SLATE, TEAL, Line2D, axis_range, caption, heading,
                                 intervals_in_millinats, plt, style_axis, whisker)

    fig, (left, right) = plt.subplots(1, 2, figsize=(15.2, 6.2), gridspec_kw={'width_ratios': (1, 1.28)})
    fig.subplots_adjust(left=.155, right=.955, bottom=.29, top=.745, wspace=.56)
    heading(fig, '29   When both corrections hurt a new pairing',
            'Four models   /   512 development texts   /   Lower loss is better')
    left.set_title('A   Same target, different cues', loc='left', fontsize=15, weight='bold', pad=14)
    right.set_title('B   Best possible choice of two corrections', loc='left', fontsize=15, weight='bold', pad=14)

    selected = example.loc[example['model'].eq('pooled')].set_index('input_position', verify_integrity=True).loc[[185, 126]]
    assert selected['bucket'].tolist() == ['tail_linked', 'tail_separate']
    left_styles = (('Native', SLATE, 'o'), ('Context A after mix', TEAL, 's'))
    for y, row in enumerate(selected.itertuples()):
        values = (row.native_nll, getattr(row, f'{A}_mix_nll'))
        assert all(2.5 <= value <= 6.8 for value in values)
        levels = (y - .14, y + .14)
        left.plot(values, levels, color=GRID, lw=2, zorder=2)
        for x, level, (_, color, marker), offset in zip(values, levels, left_styles, (9, -9), strict=True):
            left.plot(x, level, color=color, marker=marker, ms=7, zorder=3)
            left.annotate(f'{x:.2f}', (x, level), xytext=(0, offset), textcoords='offset points',
                          ha='center', va='bottom' if offset > 0 else 'top', color=color, fontsize=10)
    labels = [f'{row.display_cue} → {row.target_token.strip()}' for row in selected.itertuples()]
    left.set(yticks=(0, 1), yticklabels=labels, ylim=(1.55, -.55), xlim=(2.5, 6.8),
             xlabel='Negative log probability (nat)')
    style_axis(left)

    buckets = {'tail_first': 'First occurrence', 'tail_linked': 'Repeated pair', 'tail_separate': 'New pairing'}
    keep = effects['policy'].eq(ORACLE[0]) & effects['reference'].eq(ORACLE[1]) & effects['bucket'].isin(buckets)
    rows = intervals_in_millinats(effects.loc[keep]).set_index(['stage', 'bucket'], verify_integrity=True)
    right_styles = (('Mix', BLUE, 'o'), ('After review', TEAL, 'D'))
    for y, bucket in enumerate(buckets):
        for stage, (_, color, marker), offset in zip(STAGES, right_styles, (-.16, .16), strict=True):
            row = rows.loc[stage, bucket]
            whisker(right, y + offset, row.point_millinats, row.lower_millinats, row.upper_millinats, color, marker)
    right.set(yticks=range(len(buckets)), yticklabels=list(buckets.values()), ylim=(2.55, -.55),
              xlabel='Loss difference vs. native (millinats)')
    axis_range(right, rows)
    for ax, styles in ((left, left_styles), (right, right_styles)):
        handles = [Line2D([], [], color=color, marker=marker, ls='none', label=label)
                   for label, color, marker in styles]
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2,
                  frameon=False, fontsize=11)
    caption(fig, 'A shows two positions in one selected text, averaged across four models.\n'
                 'B uses the true next token to choose the lower-loss correction. Whiskers show 95% paired document intervals.')
    return fig


def render(root, out):
    from meeting_figures import export

    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    for name in TARGETS:
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    tables = load_sources(root)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        export(plot(tables['example'], tables['effects']), stage, STEM, **tables)
        for name in TARGETS:
            (out / name).hardlink_to(stage / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out)


if __name__ == '__main__':
    main()
