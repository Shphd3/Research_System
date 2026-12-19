"""Score evidence swaps at native E1 deployment endpoints."""
import argparse
import importlib
from itertools import permutations, product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import e1_report as report
import e1_retention as retention


trainer, sae, nr = report.trainer, report.sae, report.nr
NAMES = ('John', 'Mary', 'David', 'Mark')
COLORS = ('blue', 'green', 'brown', 'gold')
BATCH = 32
EXAMPLE_PROMPT = ' John has a blue car. Mary has a green car. David has a brown car. Mark has a gold car. John has a'


def prompt_pieces(names, colors, query):
    clauses = [(f'Ġ{NAMES[name]}', 'Ġhas', 'Ġa', f'Ġ{COLORS[color]}', 'Ġcar', '.')
               for name, color in zip(names, colors, strict=True)]
    return (*[piece for clause in clauses for piece in clause], f'Ġ{NAMES[names[query]]}', 'Ġhas', 'Ġa')


def build_design(vocab):
    """Index each prompt once and emit three partner comparisons per prompt."""
    orders = tuple(permutations(range(4)))
    keys = list(product(orders, orders, range(4)))
    lookup = {key: i for i, key in enumerate(keys)}
    pieces = [prompt_pieces(*key) for key in keys]
    tokens = np.array([[vocab[token] for token in row] for row in pieces], dtype=np.int64)
    text = np.asarray([''.join(row).replace('Ġ', ' ') for row in pieces])
    assert text[0] == EXAMPLE_PROMPT
    assert np.unique(tokens, axis=0).shape == tokens.shape
    color_ids = np.array([vocab[f'Ġ{color}'] for color in COLORS], dtype=np.int64)
    pairs, partners, irrelevant_positions, query_cross = [], [], [], []
    for original, (names, colors, query) in enumerate(keys):
        for partner in range(4):
            if partner == query:
                continue
            other = tuple(pos for pos in range(4) if pos not in (query, partner))

            def swapped(left, right):
                changed = list(colors)
                changed[left], changed[right] = changed[right], changed[left]
                return tuple(changed)

            related = swapped(query, partner)
            unrelated = swapped(*other)
            pairs.append((original, lookup[names, related, query], lookup[names, unrelated, query]))
            query_cross.append((lookup[names, colors, partner], lookup[names, related, partner]))
            partners.append(partner)
            irrelevant_positions.append(other)
    positions = np.array([query for _, _, query in keys])
    colors = np.array([color_order for _, color_order, _ in keys])
    return dict(tokens=tokens, text=text, color_ids=color_ids, name_order=np.array([order for order, _, _ in keys]),
                color_order=colors, evidence_position=positions, target=colors[np.arange(len(keys)), positions],
                prompt_index=np.array(pairs), partner_position=np.asarray(partners),
                irrelevant_positions=np.asarray(irrelevant_positions), query_cross=np.asarray(query_cross))


def pair_metrics(design, color_logp):
    original, relevant, irrelevant = design['prompt_index'].T
    gold = design['target'][original]
    partner = design['color_order'][original, design['partner_position']]
    assert np.array_equal(design['target'][relevant], partner)
    assert np.array_equal(design['target'][irrelevant], gold)
    other_before, other_after = design['query_cross'].T
    assert np.array_equal(design['target'][other_before], partner)
    assert np.array_equal(design['target'][other_after], gold)
    # Both queries and both tables use original gold i minus original gold j.
    margin = color_logp[design['prompt_index'], gold[:, None]] - color_logp[design['prompt_index'], partner[:, None]]
    cross_margin = color_logp[design['query_cross'], gold[:, None]] - color_logp[design['query_cross'], partner[:, None]]
    a, b, c = margin.T
    j_before, j_after = cross_margin.T
    predicted = color_logp.argmax(axis=-1)
    correct = ((predicted[original] == gold) & (predicted[relevant] == partner))
    return dict(margin=margin, relevant_effect=(a - b) / 2., irrelevant_effect=(a - c) / 2.,
                sign_follows=(a > 0.) & (b < 0.), four_way_both=correct,
                four_way_all_three=correct & (predicted[irrelevant] == gold), cross_margin=cross_margin,
                four_way_crossed=correct & (predicted[other_before] == partner) & (predicted[other_after] == gold),
                double_difference=((a - j_before) - (b - j_after)) / 4.)


def summarize(design, scored, paired, identity):
    positions, target = design['evidence_position'], design['target']
    pair_positions = positions[design['prompt_index'][:, 0]]
    four_way = scored['color_logp'].argmax(axis=-1) == target
    vocab_correct = scored['vocab_argmax'] == design['color_ids'][target]
    for position in ('all', 1, 2, 3, 4):
        prompts = np.ones(len(target), dtype=bool) if position == 'all' else positions == position - 1
        pairs = np.ones(len(pair_positions), dtype=bool) if position == 'all' else pair_positions == position - 1
        row = dict(**identity, evidence_position=position, n_prompts=int(prompts.sum()), n_pairs=int(pairs.sum()),
                   four_way_accuracy=float(four_way[prompts].mean()), vocab_accuracy=float(vocab_correct[prompts].mean()),
                   vocab_ce=float(-scored['correct_logp'][prompts].mean(dtype=np.float64)))
        for key in ('relevant_effect', 'irrelevant_effect'):
            values = paired[key][pairs]
            row[key] = float(values.mean(dtype=np.float64))
            row[key + '_abs_mean'] = float(np.abs(values).mean(dtype=np.float64))
        for key in ('sign_follows', 'four_way_both', 'four_way_all_three', 'four_way_crossed'):
            row[key] = float(paired[key][pairs].mean())
        row['double_difference'] = float(paired['double_difference'][pairs].mean(dtype=np.float64))
        yield row


def tokenizer_vocab(u, path, digest):
    root = u.ROOT / sae.EXTRA_CORPUS
    manifest_path = root / 'manifest.json'
    manifest_sha = u.sha(manifest_path)
    manifest = u.read(manifest_path)
    sae.verify_extra_manifest(manifest, manifest_sha)
    if path is None:
        names = [name for name in manifest['files'] if Path(name).name == 'tokenizer.json']
        assert len(names) == 1, 'supply --tokenizer and --sha256 when dclm_extra does not bind a unique tokenizer.json'
        name, = names
        path, digest = root / name, manifest['files'][name]
        assert path.resolve().is_relative_to(root.resolve())
    path = path.resolve()
    assert u.sha(path) == digest
    vocab = u.read(path)['model']['vocab']
    assert u.sha(path) == digest and u.sha(manifest_path) == manifest_sha
    return vocab, dict(path=str(path), sha256=digest, corpus_manifest_sha256=manifest_sha)


def mix_progress(arm):
    step = arm['cfg']['mix']
    with (arm['root'] / 'progress.jsonl').open() as handle:
        rows = (json.loads(line) for line in handle)
        row, = (entry for entry in rows if entry['event'] == 'eval' and entry['step'] == step)
    progress = {key: value for key, value in row.items() if key not in ('event', 'nll', 'n')}
    assert progress['inputs'] == progress['answers'] == step * arm['cfg']['batch'] * trainer.data.SPAN
    assert progress['base_steps'] == trainer.PARENT_STEPS + step
    return progress


def score(model, tokens, color_ids, target, device):
    """One native forward per batch. Normalize over the whole vocabulary in FP32."""
    assert tokens.shape[1] <= model.span if hasattr(model, 'span') else tokens.shape[1] <= model.base.span
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    colors = trainer.ids(color_ids, device)
    logps, best = [], []
    with trainer.evaluating(model):
        for start in range(0, len(tokens), BATCH):
            x = trainer.ids(tokens[start:start + BATCH], device)
            logits = trainer.predict(model, x)[:, -1].float()
            best.append(logits.argmax(dim=-1).cpu().numpy())
            logps.append((logits.index_select(-1, colors) - logits.logsumexp(-1, keepdim=True)).cpu().numpy())
    color_logp = np.concatenate(logps)
    assert np.isfinite(color_logp).all()
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    scored = dict(color_logp=color_logp, vocab_argmax=np.concatenate(best),
                  correct_logp=color_logp[np.arange(len(tokens)), target])
    cost = dict(forwards=len(logps), prompts=len(tokens), prefix_tokens=tokens.size,
                wall_seconds=perf_counter() - started, peak_allocated_bytes=peak)
    return scored, cost


def example_rows(design, scored, paired, identity):
    original = design['prompt_index'][:, 0]
    for position in range(4):
        candidates = np.flatnonzero(design['evidence_position'][original] == position)
        for i in candidates[:3]:
            row = dict(**identity, pair=int(i), evidence_position=position + 1,
                       partner_position=int(design['partner_position'][i]) + 1,
                       relevant_effect=float(paired['relevant_effect'][i]),
                       irrelevant_effect=float(paired['irrelevant_effect'][i]),
                       four_way_crossed=bool(paired['four_way_crossed'][i]),
                       double_difference=float(paired['double_difference'][i]))
            sides = ('original', 'related', 'unrelated', 'partner_original', 'partner_related')
            indices = (*design['prompt_index'][i], *design['query_cross'][i])
            margins = (*paired['margin'][i], *paired['cross_margin'][i])
            for side, j, margin in zip(sides, indices, margins, strict=True):
                row.update({f'{side}_prompt_id': int(j), f'{side}_text': design['text'][j],
                            f'{side}_answer': COLORS[design['target'][j]],
                            f'{side}_four_way_prediction': COLORS[scored['color_logp'][j].argmax()],
                            f'{side}_vocab_argmax': int(scored['vocab_argmax'][j]), f'{side}_margin': float(margin)})
            yield row


def snapshot(out, u):
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    modules = ('e1_retention', 'e1_report', 'e1_train', 'e1_model', 'nat_report', 'nat_train',
               'sae_collect', 'engine', 'per_layer', 'pyramid', 'universal', 'util')
    paths = (script, script.with_name('test_e1_evidence.py'), u.REPO / 'tools/check_assets.py',
             *(Path(importlib.import_module(name).__file__).resolve() for name in modules))
    hashes = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    return hashes


def run(tag, tags, tokenizer=None, sha256=None):
    import engine
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    assert (tokenizer is None) == (sha256 is None), 'pass --tokenizer and --sha256 together'
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (sae.EXTRA_CORPUS, sae.ORIGINAL_CORPUS, trainer.N8E, *(f'analysis/{name}' for name in tags))
    flags = [flag for asset in assets for flag in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access_sha = u.sha(receipt)
    code = snapshot(out, u)
    vocab, tokenizer_ref = tokenizer_vocab(u, tokenizer, sha256)
    design = build_design(vocab)
    assert design['tokens'].shape == (2304, 27) and design['prompt_index'].shape == (6912, 3)
    assert design['query_cross'].shape == (6912, 2)
    np.savez_compressed(out / 'design.npz', **design, names=NAMES, colors=COLORS)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    checked, sources, starts = {}, {}, {}
    models, levels, examples = [], [], []

    def measure(model, identity):
        index = len(models)
        fingerprint = engine.fingerprint(model)
        scored, cost = score(model, design['tokens'], design['color_ids'], design['target'], device)
        assert engine.fingerprint(model) == fingerprint
        paired = pair_metrics(design, scored['color_logp'])
        filename = f'model_{index:03d}.npz'
        np.savez_compressed(out / filename, **scored, **paired)
        row = dict(model_index=index, **identity)
        models.append(dict(**row, artifact=filename, model_fingerprint=fingerprint, **cost))
        levels.extend(summarize(design, scored, paired, row))
        examples.extend(example_rows(design, scored, paired, row))
        return index

    for name in tags:
        arm = report.open_arm(u, name)
        cfg, refs = arm['cfg'], arm['refs']
        arch = report.verify_inputs(u, arm, checked)
        assert refs['inputs'][sae.EXTRA_CORPUS]['manifest_sha256'] == tokenizer_ref['corpus_manifest_sha256']
        initial = {}
        base, optimizer, fingerprint = trainer.load_base(
            u, engine, cfg, initial, refs['inputs'][sae.ORIGINAL_CORPUS]['manifest_sha256'])
        del optimizer
        assert base.vocab == arch['vocab']
        assert 0 <= design['tokens'].min() and design['tokens'].max() < base.vocab
        assert fingerprint == refs['base_fingerprint'] and initial[trainer.N8E] == refs['inputs'][trainer.N8E]
        parent = refs['inputs'][trainer.N8E]['files'][f"train/{cfg['lm']}/final.pt"]
        start_key = (cfg['lm'], parent, fingerprint)
        progress = mix_progress(arm)
        if start_key not in starts:
            starts[start_key] = measure(base, dict(run=name, lm=cfg['lm'], stage='start', mode='native', step=0))
        model = trainer.build_model(base, cfg)
        retention.load_checkpoint(arm, model, 'mix', cfg['mix'], progress)
        mix = measure(model, dict(run=name, lm=cfg['lm'], stage='mix', mode=cfg['mode'], step=cfg['mix']))
        path = arm['root'] / 'manifest.json'
        mix_sha = arm['finish']['checkpoints']['mix.pt']
        assert u.sha(arm['root'] / 'mix.pt') == mix_sha and u.sha(path) == arm['manifest_sha256']
        sources[name] = dict(path=str(path), sha256=arm['manifest_sha256'], mix_sha256=mix_sha, parent_sha256=parent,
                             start_model_index=starts[start_key], mix_model_index=mix, config=cfg, references=refs)
        del model, base
    for filename, rows in (('models.csv', models), ('summary.csv', levels), ('examples.csv', examples)):
        nr.write_csv(out / filename, rows)
    settings = dict(command=[sys.executable, *sys.argv], tokenizer=tokenizer_ref, batch=BATCH,
                    prompts=2304, pairs=6912, training_updates=0, gpu=torch.cuda.get_device_name(device),
                    torch=str(torch.__version__), cuda=torch.version.cuda, autocast='bfloat16', scoring='float32',
                    deterministic=True, tf32=False, sample_prompt=EXAMPLE_PROMPT,
                    pair_columns=['original', 'relevant', 'irrelevant'],
                    query_cross_columns=['partner_query_original_table', 'partner_query_relevant_table'],
                    crossed='Four-way crossed requires the correct four-color argmax for queries i and j in both the original and relevant tables. Double difference is ((m_i_before - m_j_before) - (m_i_after - m_j_after)) / 4. Every margin uses the original color of i minus the original color of j.',
                    indices='NPZ indices and positions are zero-based. CSV evidence and partner positions are one-based. All model NPZ arrays use the shared design.npz order.',
                    margin='Original gold minus partner log probability on every side. Swap effect is half the original margin minus half the swapped margin. Absolute means average per-pair magnitudes.',
                    correctness='Sign follows requires positive original and negative relevant margins. Four-way both requires correct four-color argmax in original and relevant. All three additionally requires the unchanged answer on the irrelevant swap. Candidate ties follow the listed color order.',
                    start='Start is the native parent, evaluated once per LM and parent checkpoint. Run-to-start mapping is in the manifest.',
                    dependence='Descriptive means over the complete enumeration. Variants reuse prompts, so intervals are omitted.')
    u.save(out / 'settings.json', settings)
    nr.verify_upstream(u, checked, {})
    assert u.sha(Path(tokenizer_ref['path'])) == tokenizer_ref['sha256'] and u.sha(receipt) == access_sha
    for entry in sources.values():
        assert u.sha(Path(entry['path'])) == entry['sha256']
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_e1_evidence', settings=settings, sources=sources, upstream=checked,
                     code=code, access_sha256=access_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args(argv)
    return run(args.out, args.runs, args.tokenizer, args.sha256)


if __name__ == '__main__':
    main()
