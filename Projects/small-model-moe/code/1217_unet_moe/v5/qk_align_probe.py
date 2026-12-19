"""Recover anonymous token evidence from frozen public reads on the Q70 stream."""
import argparse
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qk_match_probe as probe


bridge, data, qr, standard, report = probe.bridge, probe.data, probe.qr, probe.standard, probe.report
roles = bridge.evidence
ROWS, HEADS, WIDTH, LAYERS = probe.ROWS, probe.HEADS, probe.WIDTH, probe.LAYERS
COMPONENTS, FLOOR, SEED_OFFSET = 4, 1e-9, 220073
ASSOCIATIONS = ('public_attention', 'row_roll', 'cooccurrence', 'public_color_column')
TABLE_METHODS = ('public_attention', 'row_roll', 'token_shuffle', 'cooccurrence', 'public_color_column',
                 'salience_echo', 'frequency_echo', 'echo_one', 'constant', 'random', 'salience_only')
BASELINES = ('head_dot', 'role_control', 'unweighted')


def bag_counts(query_ids, row_fields, vocab):
    """Return example membership by query ID and integer token counts by row."""
    membership = torch.zeros((len(query_ids), vocab), dtype=torch.bool, device=query_ids.device)
    membership.scatter_(1, query_ids, True)
    counts = row_fields.new_zeros((*row_fields.shape[:2], vocab))
    counts.scatter_add_(2, row_fields, torch.ones_like(row_fields))
    return membership, counts


def association(membership, counts, weights):
    """Average signed row evidence over examples containing each query ID."""
    support = membership.sum(0)
    present = support.nonzero(as_tuple=True)[0]
    row_evidence = (weights.unsqueeze(-1) * counts).sum(1)
    a = weights.new_zeros((membership.shape[1], counts.shape[-1]))
    a[present] = (membership[:, present].to(weights.dtype).T @ row_evidence) / support[present, None]
    return a, present, support


def max_normalize(values):
    return values / values.amax(dim=0).clamp_min(FLOOR)


def two_signals(a, present):
    """Order the signals as positive cross-ID evidence and positive same-ID evidence."""
    offdiag = a.clone()
    offdiag.fill_diagonal_(0.)
    raw = torch.stack((offdiag.amax(-1), a.diagonal()), dim=-1).clamp_min(0.)
    return raw, max_normalize(raw[present])


def lookup_tables(query_ids, row_fields, public, color, calibration, *, vocab, seed):
    """Build CPU tables from visible IDs and precomputed public measurements."""
    membership, counts = bag_counts(query_ids, row_fields, vocab)
    row_weights = dict(zip(ASSOCIATIONS, (public, public.roll(1, dims=1),
                                          torch.full_like(public, 1 / ROWS), color), strict=True))
    matrices, raw_signals, tables = {}, {}, {}
    present = membership.any(0).nonzero(as_tuple=True)[0]
    for method, weights in row_weights.items():
        a, _, support = association(membership, counts, weights)
        raw, signals = two_signals(a, present)
        tables[method] = a.new_zeros((vocab, 2))
        tables[method][present] = signals
        matrices[method], raw_signals[method] = a, raw

    torch.testing.assert_close(calibration['present_ids'], present, atol=0, rtol=0)
    occurrences = calibration['count'][present].double()
    salience = max_normalize(calibration['raw'][present, 0].clamp_min(0.))
    echo = calibration['raw'][present, 2]
    one, zero = torch.ones_like(echo), torch.zeros_like(echo)
    rng = torch.Generator(device='cpu').manual_seed(seed + SEED_OFFSET)
    donors = present[torch.randperm(len(present), generator=rng)]
    controls = dict(token_shuffle=tables['public_attention'][donors],
                    salience_echo=torch.stack((salience, echo), -1),
                    frequency_echo=torch.stack((occurrences / occurrences.max(), echo), -1),
                    echo_one=torch.stack((echo, one), -1),
                    constant=torch.stack((one, one), -1),
                    random=torch.rand((len(present), 2), generator=rng, dtype=echo.dtype),
                    salience_only=torch.stack((salience, zero), -1))
    for method, values in controls.items():
        tables[method] = public.new_zeros((vocab, 2))
        tables[method][present] = values
    details = dict(present_ids=present, row_field_ids=counts.sum((0, 1)).nonzero(as_tuple=True)[0],
                   query_example_support=support, query_occurrences=calibration['count'],
                   raw_role_evidence=calibration['raw'], token_shuffle_donor_ids=donors,
                   row_weights=torch.stack([row_weights[name] for name in ASSOCIATIONS]),
                   association=torch.stack([matrices[name] for name in ASSOCIATIONS]),
                   raw_signals=torch.stack([raw_signals[name] for name in ASSOCIATIONS]))
    return {name: tables[name] for name in TABLE_METHODS}, details


def attention_weights(q, k):
    scores = probe.head_scores(q[:, :1].double(), k[:, :, :1].double())
    return scores.squeeze(2).softmax(dim=1).mean(-1) - 1 / ROWS


def color_weights(logits, colors):
    return logits.double().gather(1, colors).softmax(dim=1) - 1 / ROWS


@torch.no_grad()
def build_lookup_tables(model, training_x, seed):
    """Fit [vocabulary, 2] lookup tables using a warmed model and warm x only.

    Returns CPU tables, the measurements needed to audit them, and setup costs.
    The model must be in eval mode. Unobserved query IDs have zero table entries.
    """
    warm = training_x[:probe.CALIBRATION_BATCHES]
    assert warm.shape == (probe.CALIBRATION_BATCHES, data.BATCH, standard.SPAN)
    assert not model.training
    words = warm.flatten(0, 1)
    assert len(words) == 1024
    device = model.tok_emb.weight.device
    started = perf_counter()
    with torch.autocast(device.type, enabled=False):
        q, k = probe.capture(model, words, verify=True)
        native = attention_weights(q, k)
        color = torch.cat([color_weights(model(batch.to(device), last=True)['logits'].cpu(), data.records(batch)[2])
                           for batch in words.split(probe.CAPTURE_BATCH)])
        evidence, salience_cost = roles.calibrate(model, warm, seed)
    query_ids = roles.query_ids(words)
    fields = torch.stack(data.records(words), dim=-1)
    tables, details = lookup_tables(query_ids, fields, native, color, evidence, vocab=model.vocab, seed=seed)
    forwards = (2 * len(words) + probe.CAPTURE_BATCH + salience_cost['backbone_forward_examples']
                + salience_cost['verification_forward_examples'])
    cost = dict(seconds=perf_counter() - started, examples=len(words),
                native_capture_forward_examples=len(words), capture_verification_forward_examples=probe.CAPTURE_BATCH,
                color_forward_examples=len(words), salience=salience_cost, backbone_forward_examples=forwards,
                backbone_forward_mac=forwards * standard.budget(model)['forward_mac_per_example'],
                native_row_score_mac=len(words) * ROWS * HEADS * WIDTH)
    return tables, details, cost


@torch.no_grad()
def capture_features(model, words):
    """Reuse native keys and Q70 oracle features. Isolate all four anonymous queries."""
    q, k, oracle = probe.capture(model, words, role_control=True)
    native = probe.head_scores(q.double(), probe.center_keys(k.double())).flatten(2)
    ids = roles.query_ids(words).sort(dim=-1).values
    first = model.layers[0]
    weight = model.tok_emb.weight
    blocks = []
    for batch in ids.split(probe.CAPTURE_BATCH):
        isolated = F.embedding(batch.to(weight.device), weight)
        projected = first.attn.q_proj(first.norm1(isolated))
        blocks.append(projected.reshape(len(batch), COMPONENTS, HEADS, WIDTH).cpu().double())
    projected = torch.cat(blocks)
    centered = probe.center_keys(k[:, :, 0].double())
    token_scores = torch.einsum('nahd,nrhd->nrah', projected, centered) / math.sqrt(WIDTH)
    return ids, token_scores, native, oracle


def anonymous_features(ids, token_scores, table):
    """Return [example, row, signal × head] with canonical token summation order."""
    ids, order = ids.sort(dim=1)
    ordered = token_scores.gather(2, order[:, None, :, None].expand_as(token_scores))
    weighted = ordered.unsqueeze(-2) * table[ids][:, None, :, :, None]
    return weighted.sum(dim=2).flatten(2)


def features_for(block, method, tables):
    ids, token_scores, native, oracle = block
    if method == 'head_dot':
        return native
    if method == 'role_control':
        return oracle
    if method == 'unweighted':
        return token_scores.sum(dim=2)
    return anonymous_features(ids, token_scores, tables[method])


def run_world(out, u, model, training, panels, world, seed):
    calibration, (mixed_x, y, group) = probe.stream_slices(training)
    tables, details, calibration_cost = build_lookup_tables(model, calibration.unflatten(0, (-1, data.BATCH)), seed)
    dest = out / f'w{world}'
    dest.mkdir()
    lookup_path = dest / 'lookup.npz'
    np.savez_compressed(lookup_path, methods=TABLE_METHODS, association_methods=ASSOCIATIONS,
                        signals=('cross_id', 'same_id'), tables=torch.stack(list(tables.values())).numpy(),
                        **{key: value.numpy() for key, value in details.items()})
    started = perf_counter()
    mixed_x = mixed_x.flatten(0, 1)
    mixed = capture_features(model, mixed_x)
    captured = {panel: capture_features(model, panels[panel]['x'].flatten(0, 1)) for panel in qr.PANELS}
    capture_seconds = perf_counter() - started
    target, matched = probe.observed_targets(mixed_x, y.flatten())
    group = group.flatten()
    positions = {panel: torch.as_tensor(panels[panel]['pos']) for panel in qr.PANELS}
    scores, fit_rows, coefficients, panels_scores, method_costs = [], [], {}, {}, []
    examples = len(target) + len(qr.PANELS) * len(probe.FUNCTIONS) * data.EVAL_ROWS
    for method in (*BASELINES, *TABLE_METHODS):
        started = perf_counter()
        train_features = features_for(mixed, method, tables)
        eval_features = {panel: features_for(block, method, tables).reshape(
            len(probe.FUNCTIONS), data.EVAL_ROWS, ROWS, -1) for panel, block in captured.items()}
        feature_seconds = perf_counter() - started
        started = perf_counter()
        fits = []
        for batches, weights, penalty, total, effective in probe.fit_prefixes(
                train_features.__getitem__, target, group, matched):
            fits.append((batches, weights))
            for e in probe.FUNCTIONS:
                fit_rows.append(dict(world=world, method=method, k=batches, e=e, features=weights.shape[-1],
                                     train_examples=int(total[e]), effective_train_examples=int(effective[e]),
                                     ridge_lambda=float(penalty[e])))
        coefficients[method] = torch.stack([weights for _, weights in fits]).numpy()
        fit_seconds = perf_counter() - started
        started = perf_counter()
        for panel, features in eval_features.items():
            raw = torch.stack([features @ weights.T for _, weights in fits])
            panels_scores[f'{method}__{panel}'] = raw.numpy()
            functions = torch.arange(len(probe.FUNCTIONS))
            for (batches, _), point in zip(fits, raw, strict=True):
                for test, dispatch in probe.DISPATCH.items():
                    picked = point[functions, :, :, torch.tensor(dispatch)].argmax(dim=-1)
                    scores.extend(probe.score_rows(world, method, batches, panel, test, picked, positions[panel]))
        width = train_features.shape[-1]
        method_costs.append(dict(world=world, method=method, feature_seconds=feature_seconds,
                                 fit_seconds=fit_seconds, score_seconds=perf_counter() - started,
                                 gram_rhs_mac=len(target) * ROWS * (width * width + width),
                                 score_mac=len(fits) * (examples - len(target)) * ROWS * width * len(probe.FUNCTIONS)))
    readouts_path, scores_path = dest / 'readouts.npz', dest / 'scores.npz'
    np.savez_compressed(readouts_path, k=probe.PREFIXES, **coefficients)
    np.savez_compressed(scores_path, k=probe.PREFIXES, **panels_scores)
    a = details['association'][:, details['present_ids']]
    norms = {name: float(matrix.norm()) for name, matrix in zip(ASSOCIATIONS, a, strict=True)}
    cost = dict(calibration=calibration_cost, capture_seconds=capture_seconds, capture_examples=examples,
                capture_backbone_forward_mac=examples * standard.budget(model)['forward_mac_per_example'],
                isolated_q_projection_mac=examples * (COMPONENTS + 2) * model.dim ** 2,
                isolated_row_score_mac=examples * ROWS * (COMPONENTS + 2) * HEADS * WIDTH,
                native_head_score_mac=examples * ROWS * LAYERS * HEADS * WIDTH)
    return scores, fit_rows, method_costs, dict(world=world, calibration_sha256=u.digest(calibration.numpy()),
                                               capture_logit_parity=True, association_frobenius=norms, cost=cost,
                                               files={path.name: u.sha(path) for path in (lookup_path, readouts_path, scores_path)})


def snapshot(out, u):
    hashes = probe.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_qk_align_probe.py')):
        hashes[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return hashes


def run(args):
    import universal as u

    started = perf_counter()
    assert all(name.isidentifier() for name in (args.tag, args.warm_run, args.warm_label))
    assert len(args.worlds) == len(set(args.worlds)) and args.threads > 0
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    out = u.ROOT / 'analysis' / args.tag
    out.mkdir(parents=True, exist_ok=False)
    warm_rel = 'v5/' + args.warm_run
    bridge.check_assets(out, u, [u.registry_id(warm_rel)], 'source_access.json')
    warm = bridge.Archive(u, warm_rel)
    assert warm.manifest['kind'] == 'v5_qk_run'
    mother = warm.read('config.json')
    standard.validate_config(mother)
    assert mother['graph'] is True and mother['bf16'] is True
    arm, = (row for row in mother['arms'] if row['label'] == args.warm_label)
    arch = standard.architecture(arm)
    assert arm['layout'] == 'rows'
    assert (arch['depth'], arch['heads'], arch['dim'], arch['span'], arch['experts'], arch['topk'], arch['balance']) == (
        LAYERS, HEADS, HEADS * WIDTH, ROWS + 1, 4, 2, 'aux')
    assert arch['rotary'] is False and arch['first_window'] is None and arch['match'] == 'gg'
    corpus_rel = 'inputs/' + mother['data']
    bridge.check_assets(out, u, [u.registry_id(corpus_rel)], 'data_access.json')
    corpus = bridge.Archive(u, corpus_rel)
    assert corpus.manifest['kind'] == 'v5_qk_evidence'
    assert warm.manifest['data_asset'] == corpus.asset and warm.manifest['data_manifest_sha256'] == corpus.manifest_sha
    assert (warm.manifest['steps'], warm.manifest['tokens_per_arm']) == (data.STEPS, data.STEPS * data.BATCH)
    assert warm.manifest['panel_order'] == list(qr.PANELS)
    fields = ('span', 'vocab', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(corpus.manifest[key] for key in fields) == (standard.SPAN, data.VOCAB, data.BATCH, data.WARM,
                                                           data.MIX, data.REVIEW, data.EVAL_ROWS, data.NOISE)
    index = {record['world']: record for record in corpus.manifest['records']}
    assert len(index) == len(corpus.manifest['records']) and index.keys() == set(corpus.manifest['worlds'])
    assert set(args.worlds) <= index.keys() & set(mother['worlds'])
    receipts = {name: u.sha(out / name) for name in ('source_access.json', 'data_access.json')}
    hashes = snapshot(out, u)
    settings = dict(command=[sys.executable, *sys.argv], options=vars(args), architecture=arch,
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                    model_dtype='float32', analysis_dtype='float64', tf32=False, model_updates=0,
                    calibration_batch_range=[0, probe.CALIBRATION_BATCHES], mixed_batch_range=[data.WARM, qr.JOINT],
                    capture_batch=probe.CAPTURE_BATCH, gram_batch=probe.GRAM_BATCH, fit_prefixes=probe.PREFIXES,
                    seed_offset=SEED_OFFSET, normalization_floor=FLOOR, dispatch=probe.DISPATCH, ridge=probe.RIDGE,
                    tables=TABLE_METHODS, baselines=BASELINES,
                    lookup='Use warm x only. Query membership counts each example once per token. Row fields retain multiplicity. Positive off-diagonal maximum precedes positive diagonal. Normalize each signal across supported query IDs. Unsupported query IDs have zero lookup entries.',
                    controls='Row roll shifts centered weights within each example. Token shuffle jointly transfers both fitted attention signals between supported IDs. Cooccurrence uses uncentered uniform row weight. Public color column uses the visible color field and frozen output logits. Constant duplicates the unweighted channel on warm support. The separate unweighted baseline sums all four token scores regardless of support.',
                    privileges='Role control uses Q70 alias and item query columns. All other isolated query features use all four query IDs. True functions partition the ridge fit and select or swap the fitted experts during evaluation. The noisy observed color determines the ridge target as in Q70. Clean row positions are used to score retrieval.',
                    features='Isolated native layer-0 norm1 and Q projection, dotted with centered native layer-0 keys, summed across tokens separately for each signal. Flatten signal before head. First row wins ties.',
                    cost_scope='Backbone MACs use the native QK standard causal accounting. Other reported MACs cover the named dot products, Gram and RHS accumulation, and score products. Timings include their enclosing computation. The ridge solver and scalar operations have no assigned MAC count.',
                    axes=dict(tables=['method', 'token', 'signal'], association=['method', 'query_token', 'row_token'],
                              row_weights=['method', 'warm_example', 'row'], readouts=['prefix', 'fit_function', 'feature'],
                              scores=['prefix', 'true_function', 'example', 'row', 'fitted_expert']))
    u.save(out / 'settings.json', settings)
    accuracy, fits, costs, records = [], [], [], []
    for world in args.worlds:
        tick = perf_counter()
        item = index[world]
        filename = f'w{world}.npz'
        assert item['file'] == filename and item['sha'] == corpus.manifest['files'][filename]
        training, panels, stream = qr.read_world(corpus.file(filename), item['sha'], u)
        seed = world + mother['seed_offset']
        expected = dict(world=world, seed=seed, data=mother['data'], data_manifest_sha256=corpus.manifest_sha,
                        data_file_sha256=item['sha'], stream_sha256=stream)
        model, _, checkpoint = bridge.load_warm(warm, expected, arm, device)
        model.eval().requires_grad_(False)
        rows, fit_rows, method_costs, evidence = run_world(out, u, model, training, panels, world, seed)
        assert qr.weights_hash(model) == checkpoint['warm_sha256']
        accuracy.extend(rows)
        fits.extend(fit_rows)
        costs.extend(method_costs)
        records.append(dict(**evidence, warm=checkpoint, stream_sha256=stream, data_file_sha256=item['sha'],
                            seconds=perf_counter() - tick))
        print(world, 'probe complete', flush=True)
    for name, rows in (('accuracy', accuracy), ('fits', fits), ('costs', costs)):
        report.write_csv(out / f'{name}.csv', rows)
    for archive in (warm, corpus):
        archive.verify()
    for path, digest in hashes.items():
        assert u.sha(Path(path)) == u.sha(out / 'src' / Path(path).name) == digest
    u.check_files(out, receipts)
    inputs = dict(warm=warm.identity(), data=corpus.identity())
    u.save(out / 'inputs.json', inputs)
    u.seal(out, dict(id=u.registry_id('analysis/' + args.tag), kind='v5_qk_align_probe', settings=settings,
                     inputs=inputs, sources=hashes, access_sha256=receipts, records=records,
                     elapsed_seconds=perf_counter() - started))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--warm-run', required=True)
    parser.add_argument('--warm-label', required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
