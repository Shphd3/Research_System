"""Locate retained E102 bindings by symmetric swaps of native parameters."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
from time import perf_counter

import universal as u
import numpy as np
import torch
from torch.nn import functional as F

import e102_train as parent


e99, e70 = parent.e99, parent.e70
BATCH = 32
PARTS = dict(Q=('attn.q_proj.weight',), K=('attn.k_proj.weight',),
             V=('attn.v_proj.weight',), O=('attn.o_proj.weight',),
             Router=('router.weight',), W1=('expert_w1',), W2=('expert_w2',),
             norm=('norm1.weight', 'norm2.weight'))


def group_definitions(model):
    """Return ordered disjoint atoms and overlapping unions of parameter names."""
    atoms = {'tok_emb': ('tok_emb.weight',), 'lm_head': ('lm_head.weight',)}
    unions = {'empty': ()}
    for i in range(model.depth):
        layer = f'L{i + 1}'
        for part, names in PARTS.items():
            atoms[f'{layer}.{part}'] = tuple(f'layers.{i}.{name}' for name in names)
        unions[layer] = tuple(name for part in PARTS for name in atoms[f'{layer}.{part}'])
        unions[f'{layer}.QK'] = atoms[f'{layer}.Q'] + atoms[f'{layer}.K']
    atoms['final_norm'] = ('final_norm.weight',)
    for part in PARTS:
        unions[part] = tuple(name for i in range(model.depth) for name in atoms[f'L{i + 1}.{part}'])
    unions['QK'] = unions['Q'] + unions['K']
    unions['VO'] = unions['V'] + unions['O']
    unions['FFN'] = unions['W1'] + unions['W2']
    unions['all'] = tuple(name for names in atoms.values() for name in names)
    assert len(unions['all']) == len(set(unions['all']))
    assert set(unions['all']) == set(dict(model.named_parameters()))
    return atoms, unions


def same_bits(left, right):
    a, b = (t.detach().contiguous().reshape(-1).view(torch.uint8) for t in (left, right))
    return (a == b).all()


class ParameterPair:
    """Snapshot two models once, then temporarily exchange named parameters."""

    def __init__(self, x, y):
        self.models = (x, y)
        self.params = tuple(dict(model.named_parameters()) for model in self.models)
        self.buffers = tuple(dict(model.named_buffers()) for model in self.models)
        for left, right in (self.params, self.buffers):
            assert left.keys() == right.keys()
            assert all((value.shape, value.dtype, value.device) ==
                       (right[name].shape, right[name].dtype, right[name].device) for name, value in left.items())
        self.original = tuple({name: p.detach().clone() for name, p in side.items()} for side in self.params)
        self.original_buffers = {name: value.detach().clone() for name, value in self.buffers[0].items()}
        self.verify(())

    @torch.no_grad()
    def verify(self, names):
        selected = set(names)
        checks = [same_bits(param, self.original[1 - i if name in selected else i][name])
                  for i, side in enumerate(self.params) for name, param in side.items()]
        checks.extend(same_bits(value, self.original_buffers[name])
                      for side in self.buffers for name, value in side.items())
        assert torch.stack(checks).all().item(), 'Parameter or buffer differs from the expected world'

    @contextmanager
    def swap(self, names):
        """Both recipients start at their own endpoint; restore even on failure."""
        names = tuple(names)
        assert len(names) == len(set(names)) and set(names) <= self.params[0].keys()
        self.verify(())
        try:
            with torch.no_grad():
                for i, side in enumerate(self.params):
                    for name in names:
                        side[name].copy_(self.original[1 - i][name])
            self.verify(names)
            yield self.models
            self.verify(names)
        finally:
            with torch.no_grad():
                for i, side in enumerate(self.params):
                    for name, param in side.items():
                        param.copy_(self.original[i][name])
                for side in self.buffers:
                    for name, value in side.items():
                        value.copy_(self.original_buffers[name])
            self.verify(())

    @torch.no_grad()
    def distances(self):
        a, b = self.original
        return dict(zip(a, torch.stack([(w.double() - b[name].double()).square().sum()
                                        for name, w in a.items()]).tolist(), strict=True))


@torch.no_grad()
def measure(model, arrays, *, batch=BATCH, last=True, bf16=False):
    """Score fixed X/Y candidates. Return arrays indexed [template, group, subject, carrier]."""
    prompts = arrays['eval_x']
    shape = prompts.shape[:-1]
    candidates = np.stack((arrays['answer_x'], arrays['answer_y']), axis=-1)
    candidates = np.broadcast_to(candidates[None, :, :, None, :], (*shape, 2)).reshape(-1, 2)
    device = next(model.parameters()).device
    inputs = torch.as_tensor(prompts.reshape(-1, prompts.shape[-1]).astype(np.int64), device=device)
    ids = torch.as_tensor(candidates.copy(), dtype=torch.long, device=device)
    training = model.training
    model.eval()
    chunks, losses, partitions, finite = [], [], [], []
    try:
        for x, targets in zip(inputs.split(batch), ids.split(batch), strict=True):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(x, last=last)['logits']
            if not last:
                logits = logits[:, -1]
            with torch.autocast(device.type, enabled=False):
                logits = logits.float()
                finite.append(torch.isfinite(logits).all())
                chunks.append(logits.gather(1, targets).double())
                losses.append(torch.stack([F.cross_entropy(logits, target, reduction='none')
                                           for target in targets.unbind(1)], dim=-1))
                partitions.append(logits.logsumexp(-1))
    finally:
        model.train(training)
    assert torch.stack(finite).all().item(), 'Non-finite vocabulary logits'
    scores = torch.cat(chunks).reshape(*shape, 2).cpu().numpy()
    nll = torch.cat(losses).reshape(*shape, 2).cpu().numpy()
    log_z = torch.cat(partitions).reshape(shape).cpu().numpy()
    assert np.isfinite(nll).all() and (nll >= 0).all() and np.isfinite(log_z).all()
    margin = scores[..., 0] - scores[..., 1]
    return dict(candidate_logits=scores, nll=nll, log_z=log_z, margin=margin,
                accuracy_x=.5 * (1. + np.sign(margin)))


def paired_effect(x, y):
    """The retained binding effect in the fixed X-candidate orientation."""
    return .5 * (x - y)


def contribution(x, y, x_from_y, y_from_x):
    return .25 * ((x - x_from_y) + (y_from_x - y))


def precision_delta(current, reference):
    result = {}
    for key in ('candidate_logits', 'margin', 'nll', 'log_z'):
        diff = current[key].astype(np.float64) - reference[key]
        assert np.isfinite(diff).all()
        result[key] = dict(max_abs=float(np.abs(diff).max()), mean_abs=float(np.abs(diff).mean()))
    return result


@contextmanager
def full_precision():
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def verify_archive(entry, arrays, world):
    step, tokens = parent.coordinate(parent.END)
    assert (entry['step'], entry['tokens'], entry['local']) == (step, tokens, parent.END)
    for key in ('entity', 'answer_x', 'answer_y', 'template_names'):
        np.testing.assert_array_equal(entry[key], arrays[key])
    margin = entry['candidate_logits'][..., 0] - entry['candidate_logits'][..., 1]
    sign = 1 if world == 'X' else -1
    np.testing.assert_array_equal(entry['log_odds'], sign * margin)
    np.testing.assert_array_equal(entry['accuracy'], .5 * (1. + np.sign(sign * margin)))
    assert entry['nll'].shape == entry['candidate_logits'].shape == (*arrays['eval_x'].shape[:-1], 2)
    return dict(entry, margin=margin)


def swap_experiment(models, arrays, archived, *, pilot=False, batch=BATCH):
    pair = ParameterPair(*models)
    atoms, unions = group_definitions(models[0])
    assert group_definitions(models[1]) == (atoms, unions)
    definitions = dict(atoms, **unions)
    names = ('all', 'empty', 'L5.Q') if pilot else tuple(definitions)
    device = next(models[0].parameters()).device
    templates = arrays['template_names'].tolist()

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    with full_precision():
        sync()
        start = perf_counter()
        baseline = tuple(measure(model, arrays, batch=batch) for model in models)
        replay = tuple(measure(model, arrays, batch=batch, last=False, bf16=True) for model in models)
        sync()
        baseline_seconds = perf_counter() - start
        effect = paired_effect(*(side['margin'] for side in baseline))
        squared = pair.distances()
        outcomes, groups, curves = [], [], []
        selected_atoms = []
        for group in names:
            params = definitions[group]
            sync()
            tick = perf_counter()
            with pair.swap(params) as (x, y):
                replaced = (measure(x, arrays, batch=batch), measure(y, arrays, batch=batch))
            sync()
            elapsed = perf_counter() - tick
            if group in ('all', 'empty'):
                reference = baseline[::-1] if group == 'all' else baseline
                for actual, expected in zip(replaced, reference, strict=True):
                    for key in expected:
                        np.testing.assert_array_equal(actual[key], expected[key])
            contrib = contribution(*(side['margin'] for side in (*baseline, *replaced)))
            if group == 'all':
                np.testing.assert_array_equal(contrib, effect)
            if group == 'empty':
                assert not contrib.any()
            if group in atoms:
                selected_atoms.append(contrib)
            outcomes.append(replaced)
            curves.append(contrib)
            groups.append(dict(group=group, atomic=group in atoms, parameters=sum(pair.params[0][p].numel() for p in params),
                               difference_norm=sum(squared[p] for p in params) ** .5, seconds=elapsed,
                               mean_contribution={name: float(value.mean()) for name, value in zip(templates, contrib, strict=True)}))
            print(group, elapsed, flush=True)
        restored = tuple(measure(model, arrays, batch=batch) for model in models)
        for actual, expected in zip(restored, baseline, strict=True):
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
        pair.verify(())

    payload = dict(group_names=np.asarray(names), template_names=arrays['template_names'],
                   entity=arrays['entity'], answer_x=arrays['answer_x'], answer_y=arrays['answer_y'],
                   eval_source_row=arrays['eval_source_row'], effect=effect,
                   contribution=np.stack(curves), contribution_per_pair=np.stack(curves).mean(axis=(-1, -2)))
    for key in baseline[0]:
        payload[f'baseline_{key}'] = np.stack([side[key] for side in baseline])
        payload[f'bf16_{key}'] = np.stack([side[key] for side in replay])
        payload[f'swap_{key}'] = np.stack([[side[key] for side in group] for group in outcomes])
    archive_delta = {world: precision_delta(replayed, verify_archive(raw, arrays, world))
                     for world, replayed, raw in zip(parent.WORLDS, replay, archived, strict=True)}
    precision = {world: precision_delta(a, b) for world, a, b in zip(parent.WORLDS, baseline, replay, strict=True)}
    template_metrics = {}
    for t, name in enumerate(templates):
        x, y = baseline
        template_metrics[name] = dict(n=int(effect[t].size), effect=float(effect[t].mean()),
                                      nll_x=float(x['nll'][t, ..., 0].mean()), nll_y=float(y['nll'][t, ..., 1].mean()),
                                      pair_accuracy=float((.5 * (x['accuracy_x'][t] + 1. - y['accuracy_x'][t])).mean()))
    if not pilot:
        reconstruction = np.sum(selected_atoms, axis=0)
        interaction = effect - reconstruction
        payload.update(additive_reconstruction=reconstruction, interaction=interaction)
        for t, name in enumerate(templates):
            template_metrics[name].update(additive_reconstruction=float(reconstruction[t].mean()),
                                          interaction=float(interaction[t].mean()))
    prompts = effect.size
    evaluations = 6 + 2 * len(names)
    record = dict(groups=groups, templates=template_metrics, fp32_vs_bf16=precision,
                  bf16_vs_archive=archive_delta, restored_exact=True, baseline_seconds=baseline_seconds,
                  compute=dict(prompts_per_measure=prompts, measurement_calls=evaluations,
                               fp32_prompt_evaluations=(evaluations - 2) * prompts,
                               bf16_prompt_evaluations=2 * prompts,
                               forward_batches=evaluations * ((prompts + batch - 1) // batch)))
    return payload, record, dict(atomic=atoms, unions=unions)


def open_complete(root):
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    checked, binding = e99.open_seal(root, tuple(manifest['files']), expected=digest)
    assert checked == manifest
    return checked, binding


def verify_worlds(arrays):
    rows = arrays['train_rows']
    local = arrays['injection_source_row'] - arrays['train_source_row'][0]
    changed, position = np.nonzero(rows[0] != rows[1])
    np.testing.assert_array_equal(changed, np.sort(local.ravel()))
    assert (position == arrays['answer_position']).all()
    assert (local >= 0).all() and (local < arrays['mix_rows']).all()
    assert (local[..., 0] // BATCH == local[..., 1] // BATCH).all()
    np.testing.assert_array_equal(arrays['answer_y'], arrays['answer_x'][:, ::-1])
    for i, world in enumerate(parent.WORLDS):
        answer = arrays[f'answer_{world.lower()}']
        np.testing.assert_array_equal(rows[i, local, arrays['answer_position'].item()], np.broadcast_to(answer, local.shape))
    np.testing.assert_array_equal(rows[:, arrays['mix_rows']:],
                                  np.broadcast_to(arrays['natural_rows'][arrays['mix_rows']:], rows[:, arrays['mix_rows']:].shape))


def run(tag, parent_tag, facts_tag, pilot):
    import datasets_plus
    import events
    import nat_data
    import per_layer
    import pyramid
    import real_data
    import sae_collect
    import telemetry
    import terms
    import transfer_data
    import util

    assert all(name.isidentifier() for name in (tag, parent_tag, facts_tag))
    home = u.ROOT / 'analysis'
    out, root, facts_root = (home / name for name in (tag, parent_tag, facts_tag))
    assert not out.exists(), out
    meta, source = open_complete(root)
    fact_meta, fact_source = open_complete(facts_root)
    assert meta['kind'] == 'v5_e102_train' and fact_meta['kind'] == 'v5_e102_facts'
    settings = u.read(root / 'settings.json')
    finish = u.read(root / 'finish.json')
    assert settings == meta['settings'] and finish == meta['finish']
    assert settings['facts'] == facts_tag and not settings['pilot']
    assert settings['worlds'] == settings['nll_candidate_order'] == list(parent.WORLDS)
    assert meta['sources']['facts']['manifest_sha256'] == fact_source['manifest_sha256']
    assert meta['sources']['facts']['files']['facts.npz'] == fact_source['files']['facts.npz'] == fact_meta['output']['sha256']
    assert all(u.read(root / world / 'config.json') == u.read(root / 'config.json') for world in parent.WORLDS)
    assert source['files']['final.pt'] == source['files']['Y/final.pt']
    arrays = parent.read_npz(facts_root / 'facts.npz')
    assert arrays['eval_x'].shape == (3, 128, 2, 2, parent.facts.SPAN)
    assert arrays['template_names'].tolist() == ['exact', 'near', 'far'] == settings['template_names']
    assert arrays['train_rows'].shape == (2, parent.END * BATCH, parent.facts.SPAN + 1)
    verify_worlds(arrays)
    cfg = u.read(root / 'config.json')
    assert cfg['arch']['engine'] == 'per_layer' and cfg['arch']['depth'] == 6 and cfg['bf16']
    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    models, archived, specs = [], [], []
    step, tokens = parent.coordinate(parent.END)
    for world in parent.WORLDS:
        file = f'{world}/final.pt'
        record = u.read(root / world / 'finish.json')
        assert record == finish['worlds'][world] and record['world'] == world
        assert record['checkpoints']['final.pt'] == dict(step=step, tokens=tokens, sha256=source['files'][file])
        model, opt, saved = e99.load_checkpoint(root / file, sha256=source['files'][file])
        spec = saved['fork_config']
        assert spec == record['spec'] and spec['rule'] == 'shared' and saved['perm'] is None
        assert saved['config'] == cfg and (saved['step'], saved['data_cursor'], saved['tokens']) == (step, step, tokens)
        assert set(opt.state) == set(model.parameters())
        assert all(s['step'].item() == step for s in opt.state.values())
        assert all(p.device == device and p.dtype == torch.float32 for p in model.parameters())
        models.append(model.eval())
        specs.append(spec)
        archived.append(parent.read_npz(root / world / f'facts_{parent.END}.npz'))
        verify_archive(archived[-1], arrays, world)
        del opt, saved
    assert specs[0] == specs[1]

    out.mkdir(exist_ok=False)
    code = e70.snapshot(out, u, (u, util, parent, parent.facts, e99, e99.fork, parent.e101, parent.e101.stage,
                                parent.engine, per_layer, pyramid, nat_data, sae_collect, datasets_plus,
                                real_data, telemetry, events, terms, transfer_data))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e106_swap.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    tick = perf_counter()
    payload, record, definitions = swap_experiment(models, arrays, archived, pilot=pilot)
    record['analysis_wall_seconds'] = perf_counter() - tick
    np.savez_compressed(out / 'swaps.npz', **payload)
    u.save(out / 'groups.json', definitions)
    u.save(out / 'results.json', record)
    for binding in (source, fact_source):
        e99.check_binding(binding)
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_e106_swap_pilot' if pilot else 'v5_e106_swap', command=sys.orig_argv,
                     parent=source, facts=fact_source, config=cfg, fork_config=specs[0], code=code,
                     coordinate=dict(step=step, tokens=tokens), batch=BATCH, results=record,
                     precision='FP32 eval with TF32 disabled. Archived BF16 scores replayed with full-sequence logits.',
                     axes='template, binding group, subject, carrier. Candidate order X,Y. Swap recipient order X,Y.',
                     interaction='Measured paired effect minus the sum of disjoint atomic contributions.',
                     torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device)))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--facts', required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.parent, args.facts, args.pilot)


if __name__ == '__main__':
    main()
