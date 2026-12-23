"""Seal paired low-exposure bindings from a training-only DCLM window.

facts.npz stores X/Y training rows as [world, document, token], including
unchanged review rows after mix_rows. eval_x axes are [template, group,
subject, carrier, time]. Pass logits in that order to binding_scores.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import shutil
import string
import sys

import numpy as np
import torch


FILES = ('train.npy', 'train_index.npy', 'tokenizer.json', 'groups.npy', 'counts.npy')
START, STOP = 510000, 566114
BATCH, ROUND_STEPS, ROUNDS, REVIEW_STEPS = 32, 64, 8, 256
VOCAB, SPAN = 8192, 256
TEMPLATES = {
    'exact': ('Ċ', 'ĠThe', 'Ġcode', 'Ġfor', 'Ġproject', None, 'Ġis'),
    'near': ('Ċ', 'ĠThe', 'Ġcode', 'Ġfor', 'Ġproject', None, 'Ġwas'),
    'far': ('Ċ', 'ĠIn', 'Ġthe', 'Ġlist', ',', 'Ġproject', None, 'Ġhas', 'Ġthe', 'Ġcode'),
}


def template_ids(vocab):
    return {name: tuple(-1 if piece is None else vocab[piece] for piece in template)
            for name, template in TEMPLATES.items()}


def render(template, entity):
    return tuple(entity if token == -1 else token for token in template)


def select_bindings(mix, vocab, groups, counts, rng, *, maximum=128, minimum=64):
    """Pair adjacent counts within frequency groups, then randomize both sides."""
    templates = template_ids(vocab)
    reserved = {vocab['.'], vocab[':'], *(i for template in templates.values() for i in template)}
    boundary = np.zeros(len(groups), dtype=bool)
    for piece, token in vocab.items():
        boundary[token] = piece.startswith(('Ġ', 'Ċ', *string.punctuation))
    occurrences = np.bincount(mix[:, :-1][boundary[mix[:, 1:]]], minlength=len(groups))
    eligible = np.array(sorted(token for piece, token in vocab.items()
                               if re.fullmatch(r'Ġ[a-z]{3,9}', piece) and token not in reserved
                               and occurrences[token] >= 2), dtype=np.int64)
    pools = []
    for tail in (False, True):
        by_group = []
        eligible_side = eligible[(groups[eligible] >= 2) == tail]
        for group in np.unique(groups[eligible_side]):
            ids = eligible_side[groups[eligible_side] == group]
            ids = ids[np.argsort(counts[ids], kind='stable')]
            pairs = ids[:2 * (len(ids) // 2)].reshape(-1, 2)
            by_group.extend(pairs.tolist())
        pools.append(np.asarray(by_group, dtype=np.int64).reshape(-1, 2))
    capacity = [len(pool) for pool in pools]
    n = min(maximum, *capacity)
    assert n >= minimum, dict(entity_pairs=capacity[0], answer_pairs=capacity[1], minimum=minimum)
    entity, answer = [pool[rng.permutation(len(pool))[:n]].copy() for pool in pools]
    for pairs in (entity, answer):
        flip = rng.integers(2, size=n).astype(bool)
        pairs[flip] = pairs[flip, ::-1]
    roles = np.stack((entity, answer))
    return entity, answer, dict(entity_pairs=capacity[0], answer_pairs=capacity[1], selected=n,
                                corpus_counts=counts[roles], carrier_complete_counts=occurrences[roles],
                                frequency_groups=groups[roles])


def document_keys(words, index):
    """Use text, token and physical IDs from the DCLM structured index."""
    for row, record in zip(words, index, strict=True):
        tokens = ('row_tokens', sha256(row.tobytes()).digest())
        if index.dtype.names is None:
            yield tokens, ('index', record.tobytes())
        else:
            yield (tokens, ('text', record['text'].tobytes()), ('tokens', record['tokens'].tobytes()),
                   ('coordinate', int(record['shard']), int(record['line'])))


def keys_union(keys):
    return {key for document in keys for key in document}


def build(mix, review, pool, mix_index, review_index, pool_index, vocab, groups, counts, *,
          seed, first_row, batch=BATCH, round_steps=ROUND_STEPS, rounds=ROUNDS,
          maximum=128, minimum=64, min_prefix=100):
    """Build both worlds from contiguous mix, review and evaluation carrier pools."""
    round_rows = batch * round_steps
    assert len(mix) == rounds * round_rows
    rng = np.random.default_rng(seed)
    entity, answer, support = select_bindings(mix, vocab, groups, counts, rng, maximum=maximum, minimum=minimum)
    n = len(entity)
    assert 2 * n <= round_rows
    templates = template_ids(vocab)
    exact = templates['exact']
    period = vocab['.']
    width = mix.shape[1]
    inject_start = width - len(exact) - 2
    answer_pos = width - 2
    assert inject_start >= min_prefix and all(width - 1 - len(t) >= min_prefix for t in templates.values())
    mix_keys = tuple(document_keys(mix, mix_index))
    review_keys = keys_union(document_keys(review, review_index))
    train_keys = keys_union(mix_keys)
    assert not train_keys.intersection(review_keys), 'mix and review documents overlap'
    train_keys.update(review_keys)
    pool_keys = tuple(document_keys(pool, pool_index))

    natural = np.concatenate((mix, review))
    worlds = np.stack((natural, natural))
    pair_rows = np.empty((rounds, n, 2), dtype=np.int64)
    injected_keys = set()
    for round_id in range(rounds):
        offset = round_id * round_rows
        batches = offset + np.arange(round_rows).reshape(round_steps, batch)
        available = np.ones(round_rows, dtype=bool)
        for group in rng.permutation(n):
            forbidden = np.r_[entity[group], answer[group]]
            for step in rng.permutation(round_steps):
                docs = batches[step]
                docs = docs[available[docs - offset]]
                docs = docs[~np.isin(mix[docs, :inject_start], forbidden).any(axis=1)]
                picked = []
                for doc in rng.permutation(docs):
                    if not injected_keys.intersection(mix_keys[doc]):
                        picked.append(doc)
                        injected_keys.update(mix_keys[doc])
                        if len(picked) == 2:
                            break
                if len(picked) == 2:
                    break
                for doc in picked:
                    injected_keys.difference_update(mix_keys[doc])
            else:
                raise AssertionError(('No matched carriers in round', round_id, int(group), n))
            pair_rows[round_id, group] = picked
            available[np.asarray(picked) - offset] = False
            for subject, doc in enumerate(picked):
                worlds[:, doc, inject_start:answer_pos] = render(exact, entity[group, subject])
                worlds[:, doc, answer_pos] = answer[group, [subject, 1 - subject]]
                worlds[:, doc, -1] = period
    changed_doc, changed_pos = np.nonzero(worlds[0] != worlds[1])
    np.testing.assert_array_equal(changed_doc, np.sort(pair_rows.ravel()))
    assert (changed_pos == answer_pos).all()
    assert (pair_rows[..., 0] // batch == pair_rows[..., 1] // batch).all()
    for world in range(2):
        np.testing.assert_array_equal(worlds[world, pair_rows, answer_pos],
                                      np.broadcast_to(answer[:, ::1 if world == 0 else -1], pair_rows.shape))
    np.testing.assert_array_equal(worlds[:, len(mix):], np.broadcast_to(review, worlds[:, len(mix):].shape))

    eval_shape = (len(templates), n, 2, 2)
    eval_rows = np.empty(eval_shape, dtype=np.int64)
    prompts = np.empty((*eval_shape, width - 1), dtype=mix.dtype)
    order = iter(rng.permutation(len(pool)))
    held_keys = set()
    for t, template in enumerate(templates.values()):
        prefix_len = width - 1 - len(template)
        for group in range(n):
            forbidden = np.r_[entity[group], answer[group]]
            for subject in range(2):
                for carrier in range(2):
                    for doc in order:
                        keys = pool_keys[doc]
                        if (not train_keys.intersection(keys) and not held_keys.intersection(keys)
                                and not np.isin(pool[doc, :prefix_len], forbidden).any()):
                            break
                    else:
                        raise AssertionError(('No isolated evaluation carrier', t, group, subject, carrier))
                    held_keys.update(keys)
                    key = (t, group, subject, carrier)
                    eval_rows[key] = doc
                    prompts[key][:prefix_len] = pool[doc, :prefix_len]
                    prompts[key][prefix_len:] = render(template, entity[group, subject])
    assert np.unique(eval_rows).size == eval_rows.size
    assert not train_keys.intersection(held_keys)
    assert not np.isin(prompts, answer).all(axis=-1).any()
    for group in range(n):
        text = prompts[:, group]
        assert not np.isin(text, answer[group]).any()
        for subject in range(2):
            assert ((text[:, subject] == entity[group, subject]).sum(axis=-1) == 1).all()
    arrays = dict(natural_rows=natural, train_rows=worlds, mix_rows=np.int64(len(mix)),
                  train_source_row=first_row + np.arange(len(natural)),
                  train_index=np.concatenate((mix_index, review_index)), entity=entity, answer_x=answer,
                  answer_y=answer[:, ::-1], injection_source_row=first_row + pair_rows,
                  injection_step=pair_rows[..., 0] // batch + 1, template_start=np.int64(inject_start),
                  answer_position=np.int64(answer_pos), exposure=np.arange(1, rounds + 1),
                  training_template=np.asarray('exact'), eval_x=prompts,
                  eval_source_row=first_row + len(natural) + eval_rows, eval_index=pool_index[eval_rows],
                  template_names=np.asarray(tuple(templates)), eval_natural_lengths=np.asarray([
                      width - 1 - len(template) for template in templates.values()]),
                  corpus_counts=support['corpus_counts'], carrier_complete_counts=support['carrier_complete_counts'],
                  frequency_groups=support['frequency_groups'])
    audit = dict(entity_pairs=support['entity_pairs'], answer_pairs=support['answer_pairs'], selected=n,
                 train_documents=len(natural), mix_documents=len(mix), review_documents=len(review),
                 injected_documents=pair_rows.size, evaluation_documents=eval_rows.size,
                 exposures_per_entity=rounds, cross_split_document_overlap=0,
                 world_difference_positions=len(changed_pos), seed=seed)
    return arrays, audit


def training_xy(arrays, world):
    """Return native-order next-token training pairs for world 'X' or 'Y'."""
    rows = arrays['train_rows'][{'X': 0, 'Y': 1}[world]]
    return rows[:, :-1], rows[:, 1:]


def binding_scores(logits_x, logits_y, answer_x):
    """Return per-prompt NLL, signed preference and paired means.

    Logits have [template, group, subject, carrier, vocab] shape. NLL's
    last axis is always [answer_X, answer_Y]. Signed log odds and signed
    choices are positive when each world's own binding scores higher.
    """
    answer_x = torch.as_tensor(answer_x, dtype=torch.long, device=logits_x.device)
    candidates = torch.stack((answer_x, answer_x.flip(1)), dim=-1)[None, :, :, None, :]
    result = {}
    for name, logits, sign in (('x', logits_x, 1), ('y', logits_y, -1)):
        scores = logits.double()
        values = scores.gather(-1, candidates.expand(*scores.shape[:-1], 2))
        result[f'nll_{name}'] = scores.logsumexp(dim=-1, keepdim=True) - values
        margin = sign * (values[..., 0] - values[..., 1])
        result[f'log_odds_{name}'] = margin
        result[f'choice_{name}'] = margin.sign()
    for key in ('log_odds', 'choice'):
        result[key] = .5 * (result[f'{key}_x'] + result[f'{key}_y'])
        result[f'{key}_mean'] = result[key].mean()
        result[f'{key}_by_template'] = result[key].mean(dim=(1, 2, 3))
    return result


def examples(arrays, vocab):
    inverse = {token: piece for piece, token in vocab.items()}

    def decode(tokens):
        return ''.join(inverse[int(token)] for token in tokens).replace('Ġ', ' ').replace('Ċ', '\n')

    entities, answers = arrays['entity'][0], arrays['answer_x'][0]
    return [dict(entity=decode([entity]).strip(),
                 training_x=decode((*render(template_ids(vocab)['exact'], entity), answers[subject], vocab['.'])),
                 training_y=decode((*render(template_ids(vocab)['exact'], entity), answers[1 - subject], vocab['.'])),
                 evaluation={name: decode(render(template, entity)) for name, template in template_ids(vocab).items()})
            for subject, entity in enumerate(entities)]


def run(tag, seed):
    import universal as u

    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    root = u.ROOT / 'inputs' / 'dclm_e2e'
    manifest_path = root / 'manifest.json'
    digest = u.sha(manifest_path)
    manifest = u.read(manifest_path)
    files = {name: manifest['files'][name] for name in FILES}
    u.check_files(root, files)
    assert u.sha(manifest_path) == digest
    train, index, groups, counts = (np.load(root / name, mmap_mode='r', allow_pickle=False)
                                    for name in ('train.npy', 'train_index.npy', 'groups.npy', 'counts.npy'))
    tokenizer = u.read(root / 'tokenizer.json')
    vocab = tokenizer['model']['vocab']
    assert tokenizer['decoder']['type'] == 'ByteLevel'
    assert train.shape == (648034, SPAN + 1) and train.dtype == np.uint16 and len(index) == len(train)
    assert groups.shape == counts.shape == (VOCAB,) and sorted(vocab.values()) == list(range(VOCAB))
    mix_stop = START + ROUNDS * ROUND_STEPS * BATCH
    review_stop = mix_stop + REVIEW_STEPS * BATCH
    spans = (slice(START, mix_stop), slice(mix_stop, review_stop), slice(review_stop, STOP))
    arrays, audit = build(*(train[part] for part in spans), *(index[part] for part in spans),
                          vocab, groups, counts, seed=seed, first_row=START)
    out.mkdir(exist_ok=False)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    code = {}
    for path in (script, script.with_name('test_e102_facts.py'), Path(u.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == code[str(path)] == u.sha(path)
    artifact = out / 'facts.npz'
    np.savez_compressed(artifact, **arrays)
    u.save(out / 'examples.json', examples(arrays, vocab))
    settings = dict(command=sys.orig_argv, seed=seed, batch=BATCH, round_steps=ROUND_STEPS,
                    rounds=ROUNDS, numpy=np.__version__, source=dict(path=str(root), manifest_sha256=digest, files=files),
                    spans={name: [part.start, part.stop] for name, part in zip(('mix', 'review', 'evaluation_pool'), spans, strict=True)},
                    source_slice_sha256={name: u.digest(train[part], index[part]) for name, part in zip(
                        ('mix', 'review', 'evaluation_pool'), spans, strict=True)},
                    templates=TEMPLATES, orientation='Seeded adjacent-count pairs within frequency group, independently oriented for entity and answer.',
                    injection='One paired batch per group per round, same absolute suffix and answer positions. Coordinates zero-based except injection_step and exposure.',
                    metric='Equal-weight paired signed log odds over templates, groups, subjects and carriers. Signed choice scores are -1, 0 or 1.',
                    output=dict(file=artifact.name, sha256=u.sha(artifact)), code=code, audit=audit)
    u.check_files(root, files)
    assert u.sha(manifest_path) == digest
    u.save(out / 'summary.json', settings)
    u.seal(out, dict(kind='v5_e102_facts', **settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--seed', type=int, default=10219)
    args = parser.parse_args(argv)
    return run(args.tag, args.seed)


if __name__ == '__main__':
    main()
