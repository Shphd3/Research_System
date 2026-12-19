"""Audit unique earlier bigram continuations at the sealed development mix checkpoints."""
import argparse
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e19_joint as joint
import e36_deploy
import e53_intervene as intervention
from e1_model import E1
from e53_match import soft_match


report, trainer, nr = intervention.report, intervention.trainer, intervention.nr
data = trainer.data
ARMS = (('e58vf', None), ('e58vd', 'soft_detach'), ('e57c', 'sep_add'), ('e57h', 'rec_match_half'))
NATIVE = ARMS[0][0]
MIX = 1024
EXAMPLE_LINE, EXAMPLE_T = 566204, 149


def candidates(tokens):
    """Use only model inputs and return the sole earlier endpoint and its successor."""
    endpoint = np.full(tokens.shape, -1, dtype=np.int64)
    suggestion = np.full_like(endpoint, -1)
    for doc, row in enumerate(tokens.tolist()):
        prior = {}
        for t in range(1, len(row)):
            pair = row[t - 1], row[t]
            previous = prior.get(pair, 0)
            if previous > 0:
                endpoint[doc, t] = previous
                suggestion[doc, t] = row[previous + 1]
            prior[pair] = t if previous == 0 else -1
    return endpoint, suggestion


def groups_for(buckets, eligible, hit):
    miss = eligible & ~hit
    common, first, seen = (buckets[key] for key in ('common', 'tail_first', 'tail_seen'))
    return dict(all_eligible=eligible, common=eligible & common, tail_first=eligible & first,
                tail_seen_hit=seen & hit, tail_seen_miss=seen & miss,
                common_hit=common & hit, common_miss=common & miss,
                all=buckets['all'], ineligible_tail_first=first & ~eligible)


def disable_read(active):
    """Run the native path on the same trained base at every layer and position."""
    return E1(active.base, 'standard', ffn_execution='selected').eval()


def token_scores(logits, targets, suggestions):
    logits = logits.float()
    loss = trainer.per_position_ce(logits, targets)
    logp = logits.log_softmax(dim=-1)
    target_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    rows, sites = suggestions.ge(0).nonzero(as_tuple=True)
    suggestion_logp = torch.full_like(target_logp, torch.nan)
    suggestion_logp[rows, sites] = logp[rows, sites, suggestions[rows, sites]]
    return loss, target_logp, suggestion_logp


def score_documents(model, held, suggestions, batch):
    scored = []
    with trainer.evaluating(model):
        for words, selected in zip(held.split(batch), suggestions.split(batch), strict=True):
            logits = trainer.predict(model, words[:, :-1])
            scored.append(tuple(value.cpu().numpy() for value in token_scores(logits, words[:, 1:], selected)))
    loss, target_logp, suggestion_logp = (np.concatenate(parts) for parts in zip(*scored, strict=True))
    assert np.isfinite(loss).all() and np.isfinite(target_logp).all()
    return dict(loss=loss, target_logp=target_logp, suggestion_logp=suggestion_logp)


def document_totals(values, masks):
    # Select before summing so undefined suggestion log probabilities do not enter totals.
    return np.stack([np.where(mask, values, 0.).sum(axis=1, dtype=np.float64) for mask in masks], axis=-1)


def comparisons(scores, groups, eligible, *, draws=joint.DRAWS):
    """Report paired target-weighted means and document-bootstrap intervals."""
    masks = list(groups.values())
    suggestion_masks = [mask & eligible for mask in masks]
    counts = np.stack([mask.sum(axis=1) for mask in (*masks, *suggestion_masks)], axis=-1)
    sums = {name: np.concatenate((document_totals(result['loss'], masks),
                                 document_totals(np.exp(result['suggestion_logp'].astype(np.float64)), suggestion_masks)),
                                axis=-1) for name, result in scores.items()}
    labels, actual, reference = [], [], []
    native = sums[NATIVE, 'normal']
    for tag, _ in ARMS[1:]:
        normal, off = sums[tag, 'normal'], sums[tag, 'off']
        for label, left, right in (('normal_minus_off', normal, off), ('normal_minus_native', normal, native),
                                   ('off_minus_native', off, native)):
            labels.append((tag, label))
            actual.append(left)
            reference.append(right)
    columns = tuple((metric, group) for metric in ('nll', 'suggestion_probability') for group in groups)
    with patch.multiple(joint, EFFECTS=tuple(labels), BUCKETS=columns):
        rows = list(joint.paired_statistics(np.stack(actual, axis=1), np.stack(reference, axis=1),
                                            counts, draws=draws))
        assert len(rows) == len(labels) * 2 * len(masks)
    stats = iter(rows)
    for run, contrast in labels:
        nll = [next(stats) for _ in masks]
        probability = [next(stats) for _ in masks]
        for bucket, loss, p in zip(groups, nll, probability, strict=True):
            yield dict(run=run, native_run=NATIVE, contrast=contrast, bucket=bucket,
                       n=loss['n'], n_documents=loss['n_documents'], run_nll=loss['run_nll'],
                       reference_nll=loss['reference_nll'], delta_nats=loss['delta_nats'],
                       nll_lower_95=loss['lower_95'], nll_upper_95=loss['upper_95'],
                       n_suggestion=p['n'], run_suggestion_probability=p['run_nll'],
                       reference_suggestion_probability=p['reference_nll'], delta_suggestion_probability=p['delta_nats'],
                       suggestion_lower_95=p['lower_95'], suggestion_upper_95=p['upper_95'], draws=draws,
                       nll_valid_draws=loss['valid_draws'], nll_zero_denominator_draws=loss['zero_denominator_draws'],
                       suggestion_valid_draws=p['valid_draws'], suggestion_zero_denominator_draws=p['zero_denominator_draws'])


def check_design(base, arm, rule):
    joint.same_design(base, arm)
    cfg = arm['cfg']
    assert cfg['mode'] == ('standard' if rule is None else 'continuous')
    if rule is None:
        assert 'reuse_gate' not in cfg
    else:
        assert cfg['reuse_gate'] == rule
    assert cfg['mix'] == MIX and MIX in cfg['eval_steps'] and cfg['ffn_execution'] == 'selected'
    assert trainer.corpus_path(cfg) == trainer.E2E_CORPUS
    assert cfg['adapter_lr'] == (0. if rule is None else .0006), arm['tag']
    arm_fields = {'mode', 'reuse_gate', 'adapter_lr'}
    assert {key: value for key, value in cfg.items() if key not in arm_fields} == {
        key: value for key, value in base['cfg'].items() if key not in arm_fields}, arm['tag']
    dev_start, dev_stop = trainer.E2E_RANGES['e2e_dev']
    start, stop = arm['stream']['test']['span']
    assert dev_start <= start < stop <= dev_stop


@torch.no_grad()
def example_match(active, held, doc, batch, t, j):
    start = doc // batch * batch
    embeddings = active.base.tok_emb(held[start:start + batch, :-1]).float()
    probability, mass, cue = soft_match(embeddings, 0, 'soft_detach')
    i = doc - start
    return dict(predecessor_probability=float(probability[i, t, j]), null_mass=1. - float(mass[i, t]),
                cue=float(cue[i, t]))


def snapshot(out, u):
    sources = intervention.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e61_prefix.py'), Path(joint.__file__).resolve()):
        sources[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return sources


def run(tag):
    import engine
    import universal as u

    started = perf_counter()
    assert tag.isidentifier() and tag not in {name for name, _ in ARMS}
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    arms = [report.open_arm(u, name) for name, _ in ARMS]
    upstream, registry = {}, {}
    for arm, (name, rule) in zip(arms, ARMS, strict=True):
        check_design(arms[0], arm, rule)
        report.verify_inputs(u, arm, upstream)
        for path in (f'analysis/{name}', *arm['refs']['inputs']):
            if path not in registry:
                registry[path] = u.registry_id(path)
    words, index, line, buckets, counts = intervention.original_documents(u, arms[0])
    endpoint, suggestion = candidates(words[:, :-1])
    target = words[:, 1:]
    eligible = endpoint >= 0
    hit = eligible & (suggestion == target)
    groups = groups_for(buckets, eligible, hit)
    doc, = np.flatnonzero(line == EXAMPLE_LINE)
    t = EXAMPLE_T
    j = int(endpoint[doc, t])
    assert (j, int(words[doc, t]), int(suggestion[doc, t]), int(target[doc, t])) == (141, 2695, 1653, 3696)
    record = index[doc]
    example_index = dict(shard=int(record['shard']), line=int(record['line']),
                         text=bytes(record['text']).hex(), tokens=bytes(record['tokens']).hex())
    example = dict(line=EXAMPLE_LINE, index=example_index, query=t, predecessor=j, input_id=2695,
                   suggestion_id=1653, target_id=3696, hit=bool(hit[doc, t]), measurements=[])
    held, suggested = trainer.ids(words, device), trainer.ids(suggestion, device)
    batch_size = arms[0]['cfg']['batch']
    scores, sources = {}, {}
    for arm, (name, rule) in zip(arms, ARMS, strict=True):
        active, binding = e36_deploy.load_mix(u, engine, arm)
        fingerprint, base_fingerprint = engine.fingerprint(active), engine.fingerprint(active.base)
        normal = score_documents(active, held, suggested, batch_size)
        scores[name, 'normal'] = normal
        sums = nr.document_sums(normal['loss'], buckets)
        max_abs = intervention.verify_normal(arm, sums, counts, line, index)
        if rule is not None:
            scores[name, 'off'] = score_documents(disable_read(active), held, suggested, batch_size)
        if rule == 'soft_detach':
            example['soft_detach_match'] = example_match(active, held, int(doc), batch_size, t, j)
        assert engine.fingerprint(active) == fingerprint and engine.fingerprint(active.base) == base_fingerprint
        manifest_path = arm['root'] / 'manifest.json'
        assert u.sha(manifest_path) == arm['manifest_sha256']
        manifest = u.read(manifest_path)
        files = {key: manifest['files'][key] for key in ('document_sums.npz', 'mix.pt', 'stream.json')}
        u.check_files(arm['root'], files)
        sources[name] = dict(manifest=str(manifest_path), manifest_sha256=arm['manifest_sha256'],
                             files=files, config=arm['cfg'], references=arm['refs'], test=arm['stream']['test'],
                             mix_fingerprint=fingerprint, trained_base_fingerprint=base_fingerprint,
                             normal_max_abs_document_nll_sum_error=max_abs, **binding)
        del active

    for (name, policy), measured in scores.items():
        assert np.array_equal(np.isfinite(measured['suggestion_logp']), eligible)
        assert np.isnan(measured['suggestion_logp'][~eligible]).all()
        example['measurements'].append(dict(run=name, policy=policy, nll=float(measured['loss'][doc, t]),
                                            target_probability=math.exp(float(measured['target_logp'][doc, t])),
                                            suggestion_probability=math.exp(float(measured['suggestion_logp'][doc, t]))))
    np.savez_compressed(out / 'positions.npz', line=line, index=index, predecessor_offset=endpoint,
                        suggestion_id=suggestion, target_id=target, eligible=eligible, hit=hit,
                        group_names=tuple(groups), group_masks=np.stack(list(groups.values())),
                        runs=[name for name, _ in scores], policies=[policy for _, policy in scores],
                        **{key: np.stack([result[key] for result in scores.values()])
                           for key in ('loss', 'target_logp', 'suggestion_logp')})
    nr.write_csv(out / 'paired.csv', list(comparisons(scores, groups, eligible)))
    u.save(out / 'example.json', example)
    nr.verify_upstream(u, upstream, {})
    for source in sources.values():
        assert u.sha(Path(source['manifest'])) == source['manifest_sha256']
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    device=str(device), precision='BF16 autocast forward and FP32 scoring', tf32=False,
                    deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    checkpoint_step=MIX, forward_paths=len(scores), training_updates=0,
                    offsets='Zero-based document input offsets. A unique matching earlier bigram ends at j<t, '
                            'and its successor j+1 is already visible. Missing offsets and suggestion IDs are -1.',
                    intervention='Off uses the native selected path on the same trained base at every layer '
                                 'and position. Native uses the independently trained e58vf mix checkpoint.',
                    denominators='NLL uses every target in its group. Suggestion probability uses only eligible '
                                 'targets in that group. Missing suggestion log probabilities are NaN in NPZ. '
                                 'Zero-denominator estimates are blank in CSV.',
                    pairing='Left minus right. Resample whole documents and divide each paired sum by its '
                            'resampled target count. Report percentile intervals over valid draws.',
                    draws=joint.DRAWS, seed=joint.SEED, bootstrap_block=joint.BLOCK,
                    arrays='Scores are path by document by target offset. Group masks are group by document '
                           'by target offset. Runs and policies label the score path axis.')
    summary = dict(settings=settings, sources=sources, upstream=upstream, registry=registry, code=code,
                   held_count=len(line), held_sha256=u.digest(words, index),
                   group_counts={key: int(mask.sum()) for key, mask in groups.items()},
                   wall_seconds=perf_counter() - started)
    u.save(out / 'summary.json', summary)
    u.seal(out, dict(kind='v5_e61_prefix', **summary))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    return run(parser.parse_args(argv).out)


if __name__ == '__main__':
    main()
