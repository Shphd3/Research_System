"""Swap visible prefix evidence at four sealed E1 mix checkpoints."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import unicodedata

import numpy as np
import torch
from torch.nn import functional as F

import e53_intervene as sealed


report, trainer, nr = sealed.report, sealed.trainer, sealed.nr
ARMS = (('e84vf', None), ('e84hf', 'rec_match_half'),
        ('e82df', 'soft_detach'), ('e82qf', 'soft_detach'))
VARIANTS = ('O', 'E', 'U')
BUCKETS = ('A', 'B', 'C', 'Common')
BUCKET_MASKS = ('tail_first', 'tail_separate', 'tail_linked', 'common')
SCORES = ('logp_u', 'logp_v', 'logp_y', 'ce', 'm')
CAP = 32


def token_types(tokenizer, size):
    """Return usable text IDs and the literal ByteLevel space-prefix flag."""
    model = tokenizer['model']
    assert model['type'] == 'BPE' and tokenizer['decoder']['type'] == 'ByteLevel'
    vocab = model['vocab']
    assert len(vocab) == size and set(vocab.values()) == set(range(size)), 'tokenizer and model IDs differ'
    special = {token['id'] for token in tokenizer['added_tokens'] if token['special']}
    # ByteLevel maps the printable Latin-1 bytes to themselves and assigns
    # the remaining bytes in order starting at U+0100.
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    remaining = sorted(set(range(256)) - set(direct))
    decoder = {chr(value): value for value in direct}
    decoder.update({chr(256 + i): value for i, value in enumerate(remaining)})
    usable = np.zeros(size, dtype=bool)
    space = np.zeros(size, dtype=bool)
    for piece, token in vocab.items():
        space[token] = piece.startswith('Ġ')
        if token in special:
            continue
        text = bytes(decoder[char] for char in piece).decode('utf-8', errors='surrogateescape')
        # Keep byte fragments. Reject pieces consisting entirely of whitespace
        # and control characters, including empty pieces.
        usable[token] = any(not char.isspace() and unicodedata.category(char) != 'Cc' for char in text)
    return usable, space


def read_tokenizer(u, arm, size):
    """Resolve the tokenizer only through the original training corpus seal."""
    original = trainer.sae.ORIGINAL_CORPUS
    root = u.ROOT / original
    manifest_path = root / 'manifest.json'
    digest = arm['refs']['inputs'][original]['manifest_sha256']
    assert u.sha(manifest_path) == digest
    manifest = u.read(manifest_path)
    chain = {str(manifest_path): digest}
    if 'tokenizer.json' not in manifest['files']:
        link_path = root / 'source.json'
        link_sha = manifest['files']['source.json']
        u.check_files(root, {'source.json': link_sha})
        chain[str(link_path)] = link_sha
        link = u.read(link_path)
        root = Path(link['root'])
        manifest_path = root / 'manifest.json'
        assert u.sha(manifest_path) == link['manifest']
        chain[str(manifest_path)] = link['manifest']
        manifest = u.read(manifest_path)
    assert 'tokenizer.json' in manifest['files'], (manifest_path, 'missing sealed training tokenizer.json')
    token_path = root / 'tokenizer.json'
    token_sha = manifest['files']['tokenizer.json']
    u.check_files(root, {'tokenizer.json': token_sha})
    types = token_types(u.read(token_path), size)
    chain[str(token_path)] = token_sha
    assert all(u.sha(Path(path)) == expected for path, expected in chain.items())
    return types, dict(path=str(token_path), sha256=token_sha, chain=chain)


def document_sites(tokens, eligible, space):
    """Yield (t, j, v_pos, w_pos) using only tokens through each t."""
    first, counts = {}, Counter()
    for t, current in enumerate(tokens.tolist()):
        counts[current] += 1
        if counts[current] == 1:
            first[current] = t
        if counts[current] != 2:
            continue
        j = first[current]
        successor = j + 1
        if t - successor < 3:
            continue
        u = tokens[successor]
        if not eligible[u] or counts[u] != 1:
            continue
        options = [k for token, k in first.items() if counts[token] == 1 and eligible[token]
                   and space[token] == space[u] and min(abs(k - q) for q in (j, successor, t)) >= 2]
        options.sort(key=lambda k: (abs(k - successor), k))
        if options:
            v = options[0]
            for w in options[1:]:
                if abs(w - v) >= 2:
                    yield t, j, v, w
                    break


def select_sites(tokens, eligible, space):
    sites, before = [], []
    for doc, row in enumerate(tokens):
        found = list(document_sites(row, eligible, space))
        before.append(len(found))
        sites.extend((doc, *site) for site in found[:CAP])
    columns = np.asarray(sites, dtype=np.int64).reshape(-1, 5).T
    data = dict(zip(('doc', 't', 'j', 'v_pos', 'w_pos'), columns, strict=True))
    doc, t, j, v_pos, w_pos = columns
    u_pos = j + 1
    data.update(u_pos=u_pos, x=tokens[doc, t], u=tokens[doc, u_pos],
                v=tokens[doc, v_pos], w=tokens[doc, w_pos],
                left_hit=(j > 0) & (tokens[doc, np.maximum(j - 1, 0)] == tokens[doc, t - 1]))
    return data, np.asarray(before, dtype=np.int64)


def variant_rows(original, sites, variant):
    if variant == 'O':
        return original
    rows = np.arange(len(original))
    left = sites['u_pos'] if variant == 'E' else sites['w_pos']
    right = sites['v_pos']
    result = original.copy()
    result[rows, left], result[rows, right] = original[rows, right], original[rows, left]
    return result


def target_buckets(masks, sites):
    doc, t = sites['doc'], sites['t']
    blocks = np.stack([masks[name][doc, t] for name in BUCKET_MASKS])
    assert (blocks.sum(axis=0) == 1).all()
    return np.asarray(BUCKETS)[blocks.argmax(axis=0)]


def score_rows(logits, ids):
    scores = logits.float()
    picked = scores.gather(-1, ids)
    logp = scores.log_softmax(-1).gather(-1, ids)
    ce = F.cross_entropy(scores, ids[:, 2], reduction='none')
    values = torch.cat((logp, ce[:, None], (picked[:, 0] - picked[:, 1])[:, None]), dim=1)
    return values.cpu().numpy(), scores.argmax(-1).cpu().numpy()


def evaluate(model, held, prefix, sites, batch, device):
    doc, t = sites['doc'], sites['t']
    ids = trainer.ids(np.stack([sites[key] for key in ('u', 'v', 'y')], axis=1), device)
    pos = trainer.ids(t, device)
    full = np.empty((len(t), len(SCORES)), dtype=np.float32)
    full_top1 = np.empty(len(t), dtype=np.int64)
    scores = np.empty((len(VARIANTS), *full.shape), dtype=np.float32)
    top1 = np.empty((len(VARIANTS), len(t)), dtype=np.int64)
    losses = []
    with trainer.evaluating(model):
        for start in range(0, len(held), batch):
            words = held[start:start + batch]
            x, y = words[:, :-1], words[:, 1:]
            logits = trainer.predict(model, x)
            torch.testing.assert_close(trainer.predict(model, x), logits, atol=0., rtol=0.)
            losses.append(trainer.per_position_ce(logits.float(), y).cpu().numpy())
            a, b = np.searchsorted(doc, (start, start + len(words)))
            if a < b:
                rows = trainer.ids(doc[a:b] - start, device)
                full[a:b], full_top1[a:b] = score_rows(logits[rows, pos[a:b]], ids[a:b])
        del logits
        for variant_i, variant in enumerate(VARIANTS):
            for start in range(0, len(t), batch):
                part = slice(start, start + batch)
                local = {key: sites[key][part] for key in ('u_pos', 'v_pos', 'w_pos')}
                tokens = trainer.ids(variant_rows(prefix[part], local, variant), device)
                n = len(tokens)
                if n < batch:
                    tokens = torch.cat((tokens, tokens[-1:].expand(batch - n, -1)))
                logits = trainer.predict(model, tokens)
                selected = logits[torch.arange(n, device=device), pos[part]]
                scores[variant_i, part], top1[variant_i, part] = score_rows(selected, ids[part])
    assert np.isfinite(scores).all() and np.isfinite(full).all()
    return np.concatenate(losses), full, full_top1, scores, top1


def groups_for(sites):
    hit = sites['left_hit']
    u_true, v_true = (sites[word] == sites['y'] for word in ('u', 'v'))
    return {'all': np.ones_like(hit), 'left_hit': hit, 'left_miss': ~hit,
            **{name: sites['bucket'] == name for name in BUCKETS},
            'u_true': u_true, 'u_not_true': ~u_true, 'v_true': v_true, 'v_not_true': ~v_true}


def metric_rows(run, sites, scores, groups):
    for group, take in groups.items():
        n = int(take.sum())
        ce = scores[:, take, SCORES.index('ce')]
        o, e, u = scores[:, take, SCORES.index('m')].astype(np.float64)
        flips = {}
        for name, before in (('O_to_E', o), ('U_to_E', u)):
            preferred = before > 0
            denominator = int(preferred.sum())
            count = int((preferred & (e < 0)).sum())
            flips.update({f'{name}_flip_n': count, f'{name}_flip_denominator': denominator,
                          f'{name}_flip_rate': count / denominator if denominator else None})
        yield dict(run=run, group=group, n=n, n_documents=int(np.unique(sites['doc'][take]).size),
                   suggestion_hit_rate=float((sites['u'][take] == sites['y'][take]).mean()) if n else None,
                   **{f'ce_{name}': float(values.mean(dtype=np.float64)) if n else None
                      for name, values in zip(VARIANTS, ce, strict=True)},
                   m_U_minus_E=float((u - e).mean()) if n else None,
                   m_O_minus_U=float((o - u).mean()) if n else None,
                   m_O_minus_E=float((o - e).mean()) if n else None, **flips)


def verify_design(arms):
    first = arms[0]
    lo, hi = trainer.E2E_RANGES['e2e_dev']
    start, stop = first['stream']['test']['span']
    assert lo <= start < stop <= hi
    for arm, (name, rule) in zip(arms, ARMS, strict=True):
        cfg = arm['cfg']
        assert arm['tag'] == name and arm['refs'] == first['refs'] and arm['stream'] == first['stream']
        assert cfg['corpus'] == 'dclm_e2e' and cfg['lm'] in trainer.E70_SEEDS
        assert cfg['ffn_execution'] == 'selected' and cfg['batch'] == 16 and cfg['mix'] == first['cfg']['mix']
        assert cfg['mix_credit'] == 'policy_frequency' and cfg['mix_extra'] == .05
        assert cfg['mode'] == ('standard' if rule is None else 'continuous') and cfg.get('reuse_gate') == rule
        if name == 'e82qf':
            assert cfg['focus'] == dict(layer=4, head=3, scale=.125, gate='query', gain=3, teacher='ce')
        else:
            assert 'focus' not in cfg
        with np.load(arm['root'] / 'document_sums.npz', allow_pickle=False) as saved:
            assert saved['steps'][0] == 0
            initial = saved['sums'][0]
        if arm is first:
            baseline = initial
        else:
            np.testing.assert_array_equal(initial, baseline, err_msg=f'{name} sealed initial DEV sums')


def run(tag):
    import engine
    import universal as u

    started = perf_counter()
    assert tag.isidentifier() and tag not in {name for name, _ in ARMS}
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    arms = [report.open_arm(u, name) for name, _ in ARMS]
    upstream = {}
    arch = [report.verify_inputs(u, arm, upstream) for arm in arms]
    assert all(item == arch[0] for item in arch) and arch[0]['depth'] == 6
    verify_design(arms)
    anchor = arms[0]
    documents = sealed.original_documents(u, anchor)
    words, index, line, masks, counts = documents
    _, _, vocab_groups = report.load_corpus(u, anchor)
    (usable, space), tokenizer = read_tokenizer(u, anchor, arch[0]['vocab'])
    assert vocab_groups.shape == usable.shape and words.min() >= 0 and words.max() < len(usable)
    tokens = words[:, :-1]
    sites, before = select_sites(tokens, usable & (vocab_groups >= 2), space)
    doc, t = sites['doc'], sites['t']
    sites.update(y=words[doc, t + 1], line=line[doc], index=index[doc], bucket=target_buckets(masks, sites))
    prefix = np.where(np.arange(tokens.shape[1]) <= t[:, None], tokens[doc], 0).astype(tokens.dtype)
    groups = groups_for(sites)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = trainer.ids(words, device)
    results, sources, metrics = [], {}, []
    for arm in arms:
        tick = perf_counter()
        name, cfg = arm['tag'], arm['cfg']
        torch.cuda.reset_peak_memory_stats(device)
        model, binding = sealed.e36_deploy.load_mix(u, engine, arm)
        model.requires_grad_(False)
        fingerprint = engine.fingerprint(model)
        loss, full, full_top1, scores, top1 = evaluate(model, held, prefix, sites, cfg['batch'], device)
        error = sealed.verify_normal(arm, nr.document_sums(loss, masks), counts, line, index)
        assert engine.fingerprint(model) == fingerprint
        original_error = scores[0] - full
        results.append(dict(scores=scores, top1_id=top1, full_scores=full, full_top1_id=full_top1,
                            O_minus_full=original_error, O_full_top1_match=top1[0] == full_top1))
        metrics.extend(metric_rows(name, sites, scores, groups))
        manifest_path = arm['root'] / 'manifest.json'
        assert u.sha(manifest_path) == arm['manifest_sha256']
        manifest = u.read(manifest_path)
        files = {key: manifest['files'][key] for key in ('mix.pt', 'stream.json', 'document_sums.npz', 'config.json')}
        sources[name] = dict(path=str(manifest_path), sha256=arm['manifest_sha256'], files=files, config=cfg,
                             mix_fingerprint=fingerprint, full_document_sum_max_abs=error,
                             o_minus_full_abs_quantiles={key: np.quantile(np.abs(original_error[:, i]),
                                                                           [0., .5, .95, 1.]).tolist() if len(t) else None
                                                         for i, key in enumerate(SCORES)},
                             o_full_top1_mismatches=int((top1[0] != full_top1).sum()),
                             wall_seconds=perf_counter() - tick,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(device), **binding)
        print(name, 'full DEV verified', error, 'O versus full top1 mismatches',
              sources[name]['o_full_top1_mismatches'], flush=True)
        del model

    out.mkdir(exist_ok=False)
    code = sealed.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e87_swap.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    np.savez_compressed(out / 'positions.npz', arms=[name for name, _ in ARMS], variants=VARIANTS,
                        score_names=SCORES, prefix_tokens=prefix, **sites,
                        document_line=line, document_index=index, eligible_before_cap=before,
                        eligible_after_cap=np.minimum(before, CAP),
                        group_names=tuple(groups), group_masks=np.stack(list(groups.values())),
                        **{key: np.stack([result[key] for result in results]) for key in results[0]})
    nr.write_csv(out / 'metrics.csv', metrics)
    nr.verify_upstream(u, upstream, {})
    for source in sources.values():
        path = Path(source['path'])
        u.check_files(path.parent, source['files'])
        assert u.sha(path) == source['sha256']
    for path, digest in tokenizer['chain'].items():
        assert u.sha(Path(path)) == digest
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__), python=sys.version,
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    device=str(device), autocast='bfloat16', scoring='float32', deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], checkpoint='mix.pt', training_updates=0,
                    held_sha256=u.digest(words, index), positions=len(t), candidates_before_cap=int(before.sum()),
                    cap_per_document=CAP, batch=16,
                    selection='Sole earlier current-token occurrence j. Its unique tail successor u is at least '
                              'three slots back. Choose unique tail v then w by distance to j+1 and offset, '
                              'each at distance at least two from j, j+1 and t, and from each other. '
                              'Match literal Ġ prefix. Omit special IDs and byte-decoded whitespace/control-only '
                              'pieces. Retain partial UTF-8 pieces. Assign target buckets after selection.',
                    variants=dict(O='Visible original prefix', E='Swap u with v', U='Swap w with v'),
                    offsets='Zero-based. x is current token ID. prefix_tokens is O with zero after t.',
                    groups='Every site has a word match. left_hit additionally matches both left neighbors. '
                           'A is unseen tail, B is seen tail without the current-token transition, C has '
                           'that transition. Suggestion hit means u equals the original gold token.',
                    flip='For each starting condition O or U, divide strict switches to m(E)<0 by the count '
                         'with starting m>0. Ties satisfy neither strict preference. Empty rates are blank.',
                    arrays=dict(scores=['arm', 'variant', 'position', 'score'],
                                top1_id=['arm', 'variant', 'position'], full_scores=['arm', 'position', 'score'],
                                O_minus_full=['arm', 'position', 'score']),
                    full_audit='Repeat original full-document logits exactly and verify original archived CE sums '
                               'with E53 tolerances. Report padded O minus full separately without correction.',
                    o_full_abs_quantiles=[0., .5, .95, 1.], wall_seconds=perf_counter() - started)
    receipt = dict(settings=settings, sources=sources, upstream=upstream, tokenizer=tokenizer, code=code)
    u.save(out / 'summary.json', receipt)
    u.seal(out, dict(kind='v5_e87_swap', **receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_tag')
    return run(parser.parse_args(argv).out_tag)


if __name__ == '__main__':
    main()
