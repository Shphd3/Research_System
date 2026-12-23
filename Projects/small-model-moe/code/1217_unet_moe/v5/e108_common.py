"""Prepare one common review stream and intervene only on CE supervision."""
import argparse
from pathlib import Path
import shutil
import sys

import universal as u
import numpy as np
import torch
from torch.nn import functional as F

import e102_facts as facts
import e102_train as train


e99, e70 = train.e99, train.e70
MODES = ('mixed', 'common', 'random', 'zero')
BATCH = facts.BATCH
STEPS = 2048
EXTRA_START = 566114
EXTRA_ROWS = (STEPS - facts.REVIEW_STEPS) * BATCH
RANDOM_SEED = 10821


def binding_patterns(arrays, vocab):
    """Compile the exact prompt followed by either of its two paired answers."""
    exact = facts.template_ids(vocab)['exact']
    return frozenset((*facts.render(exact, int(entity)), int(answer))
                     for entity, a, b in zip(arrays['entity'].flat, arrays['answer_x'].flat,
                                             arrays['answer_y'].flat, strict=True)
                     for answer in (a, b))


def has_binding(row, patterns, anchor, width):
    candidates = np.flatnonzero(row[:len(row) - width + 1] == anchor)
    return any(tuple(row[i:i + width]) in patterns for i in candidates)


def document_keys(words, index, namespace):
    """Scope physical coordinates to their corpus. Content keys cross corpora."""
    for keys in facts.document_keys(words, index):
        yield tuple((namespace, *key) if key[0] in ('coordinate', 'index') else key for key in keys)


def build(arrays, train_rows, train_index, pretrain, pretrain_index, dev, dev_index, vocab, *,
          new_start=EXTRA_START, new_rows=EXTRA_ROWS):
    """Return rows, original indices, source rows, and a sequential selection audit."""
    cut = int(arrays['mix_rows'])
    source = arrays['train_source_row']
    natural = arrays['natural_rows']
    np.testing.assert_array_equal(train_rows[source], natural)
    np.testing.assert_array_equal(train_index[source], arrays['train_index'])
    eval_rows = arrays['eval_source_row'].ravel()
    np.testing.assert_array_equal(train_index[eval_rows], arrays['eval_index'].reshape(-1),
                                  err_msg='E102 evaluation index mismatch')
    assert len(source) and max(source.max(), eval_rows.max()) < new_start
    held = natural[cut:]
    for world in arrays['train_rows']:
        np.testing.assert_array_equal(world[cut:], held)
    blocked = set()
    for words, ids, namespace in ((pretrain, pretrain_index, 'dclm'), (dev, dev_index, 'dclm'),
                                  (natural[:cut], train_index[source[:cut]], 'dclm_e2e'),
                                  (train_rows[eval_rows], train_index[eval_rows], 'dclm_e2e')):
        blocked.update(facts.keys_union(document_keys(words, ids, namespace)))
    reserved = blocked.copy()
    for line, keys in zip(source[cut:], document_keys(held, train_index[source[cut:]], 'dclm_e2e'), strict=True):
        assert not reserved.intersection(keys), ('review identity overlap', int(line))
        reserved.update(keys)

    patterns = binding_patterns(arrays, vocab)
    anchor = vocab[facts.TEMPLATES['exact'][0]]
    width = len(facts.TEMPLATES['exact']) + 1
    historic_hits = [int(line) for line, row in zip(source[cut:], held, strict=True)
                     if has_binding(row, patterns, anchor, width)]
    chosen, excluded = [], []
    consumed = new_start
    for line, keys in enumerate(document_keys(train_rows[new_start:], train_index[new_start:], 'dclm_e2e'), new_start):
        if len(chosen) == new_rows:
            break
        consumed = line + 1
        duplicate = bool(reserved.intersection(keys))
        binding = has_binding(train_rows[line], patterns, anchor, width)
        if duplicate or binding:
            excluded.append(dict(source_row=line, duplicate=duplicate, binding=binding))
            continue
        reserved.update(keys)
        chosen.append(line)
    assert len(chosen) == new_rows, ('insufficient unseen rows', new_rows, len(chosen))
    source_rows = np.concatenate((source[cut:], np.asarray(chosen, dtype=np.int64)))
    audit = dict(review_rows=len(held), new_rows=len(chosen), scanned_span=[new_start, consumed],
                 excluded=excluded, review_binding_rows=historic_hits, pattern_count=len(patterns))
    return train_rows[source_rows], train_index[source_rows], source_rows, audit


def position_labels(rows, groups, *, batch=BATCH):
    gold = rows[:, 1:].reshape(-1, batch * (rows.shape[1] - 1))
    return groups[gold] < 2


def pack(rows, groups, mode, device, seed=RANDOM_SEED, *, batch=BATCH):
    """Return an engine.Steps bundle and per-update active target counts.

    The bundle counts all target positions, including positions masked out of
    CE. Random permutes the Common mask independently within each update.
    """
    assert mode in MODES
    span = rows.shape[1] - 1
    x = np.ascontiguousarray(rows[:, :-1], dtype=np.int64).reshape(-1, batch, span)
    y = np.ascontiguousarray(rows[:, 1:], dtype=np.int64).reshape(x.shape)
    steps = len(x)
    counts = np.full(steps, batch * span, dtype=np.int64)
    if mode == 'mixed':
        active = counts.copy()
    else:
        common = position_labels(rows, groups, batch=batch)
        if mode == 'zero':
            keep = np.zeros_like(common)
        elif mode == 'random':
            keep = np.random.default_rng(seed).permuted(common, axis=1)
        else:
            keep = common
        active = keep.sum(axis=1, dtype=np.int64)
        y[~keep.reshape(x.shape)] = -100
    return dict(x=torch.as_tensor(x, device=device), y=torch.as_tensor(y, device=device),
                steps=steps, counts=counts), active


def masked_iteration(cfg, model, opt, x, y, lr, guard=None):
    """Use the full position denominator, including for the all-ignored batch."""
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'].copy_(lr * group['scale'])
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        result = model(x)
        ce = F.cross_entropy(result['logits'].float().flatten(0, 1), y.flatten(),
                             ignore_index=-100, reduction='sum') / y.numel()
        aux, loads = result['aux'], result['loads']
        total = ce + cfg['lb'] * aux
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
    opt.step()
    if guard is not None:
        guard.apply(model)
    model.update_balance(loads)
    return torch.stack((ce.detach(), aux.detach(), norm.detach(), total.detach(), *loads.detach().flatten().unbind()))


def iteration_for(mode):
    assert mode in MODES
    return train.shared_iteration if mode == 'mixed' else masked_iteration


def load_prepared(root, *, expected=None):
    """Return verified memory-mapped rows, groups and manifest provenance."""
    root = Path(root)
    sha = u.sha(root / 'manifest.json')
    if expected is not None:
        assert sha == expected
    meta = u.read(root / 'manifest.json')
    checked, receipt = e99.open_seal(root, tuple(meta['files']), expected=sha)
    assert meta == checked and meta['kind'] == 'v5_e108_common'
    rows, groups = (np.load(root / f'{name}.npy', mmap_mode='r', allow_pickle=False) for name in ('rows', 'groups'))
    assert rows.shape == (STEPS * BATCH, facts.SPAN + 1) and rows.dtype == np.uint16
    assert groups.shape == (facts.VOCAB,)
    return rows, groups, meta, receipt


def run(tag, facts_tag):
    import util

    assert tag.isidentifier() and facts_tag.isidentifier()
    home = u.ROOT / 'analysis'
    out, facts_root = home / tag, home / facts_tag
    assert not out.exists(), out
    facts_meta, fact_binding = e99.open_seal(facts_root, ('facts.npz', 'summary.json'))
    assert facts_meta['kind'] == 'v5_e102_facts' and fact_binding['files']['facts.npz'] == facts_meta['output']['sha256']
    extended = u.ROOT / 'inputs' / 'dclm_e2e'
    source = facts_meta['source']
    _, extended_binding = e99.open_seal(extended, facts.FILES, expected=source['manifest_sha256'])
    assert extended_binding['files'] == source['files']
    corpus = u.ROOT / e70.DATA
    corpus_meta, corpus_binding = e99.open_seal(corpus, e70.INPUT_FILES)
    assert (corpus_meta['kind'], corpus_meta['span'], corpus_meta['vocab']) == ('natural', e70.SPAN, facts.VOCAB)
    rows, index, groups, counts = (np.load(extended / name, mmap_mode='r', allow_pickle=False)
                                  for name in ('train.npy', 'train_index.npy', 'groups.npy', 'counts.npy'))
    original, original_index, original_groups, dev, dev_index = (
        np.load(corpus / name, mmap_mode='r', allow_pickle=False) for name in e70.INPUT_FILES)
    np.testing.assert_array_equal(groups, original_groups)
    assert groups.shape == counts.shape == (facts.VOCAB,)
    assert rows.shape == (648034, facts.SPAN + 1) and rows.dtype == np.uint16 and len(rows) == len(index)
    tokenizer = u.read(extended / 'tokenizer.json')
    assert tokenizer['decoder']['type'] == 'ByteLevel'
    vocab = tokenizer['model']['vocab']
    arrays = train.read_npz(facts_root / 'facts.npz')
    mix_stop = facts.START + train.MIX * BATCH
    review_stop = mix_stop + facts.REVIEW_STEPS * BATCH
    assert arrays['mix_rows'] == mix_stop - facts.START
    np.testing.assert_array_equal(arrays['train_source_row'], np.arange(facts.START, review_stop))
    eval_source = arrays['eval_source_row']
    assert ((review_stop <= eval_source) & (eval_source < EXTRA_START)).all()
    assert original[:e70.ROWS].shape == (e70.ROWS, e70.SPAN + 1)
    assert dev[:e70.DEV_ROWS].shape == (e70.DEV_ROWS, e70.SPAN + 1)
    selected, indices, lines, audit = build(arrays, rows, index, original[:e70.ROWS], original_index[:e70.ROWS],
                                             dev[:e70.DEV_ROWS], dev_index[:e70.DEV_ROWS], vocab)
    assert audit['review_rows'] == facts.REVIEW_STEPS * BATCH
    assert selected.shape == (STEPS * BATCH, facts.SPAN + 1) and selected.dtype == np.uint16
    assert max(selected.max(), arrays['answer_x'].max(), arrays['answer_y'].max()) < len(groups)
    common = position_labels(selected, groups)
    full_count = np.full(STEPS, BATCH * facts.SPAN, dtype=np.int64)
    common_count = common.sum(axis=1, dtype=np.int64)
    cut = audit['review_rows']
    answers = arrays['answer_x']
    frequency = {'corpus': counts[answers].tolist()}
    for name, part in (('review', selected[:cut]), ('new', selected[cut:])):
        frequency[name] = dict(input=np.bincount(part[:, :-1].ravel(), minlength=len(groups))[answers].tolist(),
                               target=np.bincount(part[:, 1:].ravel(), minlength=len(groups))[answers].tolist())
    phase_counts = {name: dict(common=int(common_count[part].sum()), tail=int((full_count - common_count)[part].sum()),
                               words=int(full_count[part].sum()), documents=len(selected[docs]))
                    for name, part, docs in (('review', slice(None, facts.REVIEW_STEPS), slice(None, cut)),
                                             ('new', slice(facts.REVIEW_STEPS, None), slice(cut, None)))}
    out.mkdir(exist_ok=False)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e108_common.py'), *(Path(module.__file__).resolve() for module in
             (u, util, facts, train, e99, e70, train.engine, train.e101, train.e101.stage, e99.fork)))
    code = {}
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == code[str(path)] == u.sha(path)
    for name, values in (('rows', selected), ('index', indices), ('source_rows', lines), ('groups', groups)):
        np.save(out / f'{name}.npy', values, allow_pickle=False)
    np.savez_compressed(out / 'labels.npz', common=common.reshape(STEPS, BATCH, facts.SPAN),
                        counts=full_count, common_count=common_count, tail_count=full_count - common_count)
    u.save(out / 'selection.json', audit)
    bindings = dict(facts=fact_binding, dclm_e2e=extended_binding, dclm=corpus_binding)
    for binding in bindings.values():
        e99.check_binding(binding)
    settings = dict(command=sys.orig_argv, steps=STEPS, batch=BATCH, span=facts.SPAN, review_steps=facts.REVIEW_STEPS,
                    random_seed=RANDOM_SEED, stream_sha256=u.digest(selected),
                    common_oracle_sha256=u.digest(selected[:cut], lines[:cut], indices[:cut]),
                    reviewed_sources=dict(pretrain=[0, e70.ROWS], dev=[0, e70.DEV_ROWS]),
                    deduplication='Text, token and full-row keys cross corpora. Physical coordinates are scoped to the corpus seal.',
                    binding_exclusion='Exact tokenized prompt with its entity and either of its paired answers. Historical hits are reported and retained.',
                    denominator='All input positions per update, including positions ignored by CE.',
                    label_axes=['update', 'document', 'position'], phase_counts=phase_counts,
                    answer_ids=answers.tolist(), answer_frequency=frequency, sources=bindings, code=code)
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e108_common', **settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--facts', required=True)
    args = parser.parse_args(argv)
    return run(args.tag, args.facts)


if __name__ == '__main__':
    main()
