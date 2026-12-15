"""Audit Round 1 answer pairs against the published OWA proof theories."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'round1_long_range'))
from build_proofwriter import atom, deductive_closure, entities, ground_rules

ROOT = Path('/data/250010109/MoE_Router/experiments/1130_long_range_reasoning')
OUT = ROOT / 'round2_causal_circuit'
BASE = {
    'qwen06': Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official'),
    'qwen35': Path('/mnt/bucket/109_cache_dir/model_cache/Qwen/Qwen3.5-2B-Base'),
}


def content(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save_jsonl(path, rows):
    with path.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def save_csv(path, rows):
    if rows:
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def replace_span(text, start, end, old, new):
    line = text[start:end]
    hits = list(re.finditer(r'(?<!\w)' + re.escape(old) + r'(?!\w)', line))
    if hits:
        hit = hits[-1]
        return start + hit.start(), start + hit.end(), new


def edit_text(prompt, edit):
    start, end, value = edit
    return prompt[:start] + value + prompt[end:]


def token_audit(encode, enc, edited):
    other = encode(edited)
    if len(enc.ids) != len(other.ids):
        return None
    changed = [i for i, (a, b) in enumerate(zip(enc.ids, other.ids)) if a != b]
    if not changed or changed[0] == 0 or changed[-1] - changed[0] > 3:
        return None
    return [changed[0], changed[-1] + 1]


def proof_pairs(doc, source, probe, encode):
    prompt = probe['prompt']
    idx = probe['step_id']
    prefix_steps = doc['steps'][:idx]
    target_id = doc['steps'][idx]['source_id']
    ints = {rec['id']: atom(rec) for rec in doc['source']['proof_graph']['intermediates']}
    gold = ints[target_id]
    gold_text = probe['options'][probe['gold']]
    foil_text = probe['options'][1 - probe['gold']]
    common = gold_text.removesuffix(gold[2] + '.')
    if gold_text != common + gold[2] + '.' or not foil_text.startswith(common) or not foil_text.endswith('.'):
        return None, 'candidate_render_mismatch'
    foil = (*gold[:2], foil_text[len(common):-1], gold[3])
    facts = {r['id']: r for r in source['facts']}
    rules = {r['id']: r for r in source['rules']}
    known = [ints[s['source_id']] for s in prefix_steps if s['role'] == 'inference']
    names = entities([atom(r) for r in facts.values()] + [atom(r['conclusion']) for r in rules.values()]
                     + [atom(p) for r in rules.values() for p in r['premises']])
    grounded = ground_rules(rules, names)
    fact_atoms = {i: atom(rec) for i, rec in facts.items()}
    original = deductive_closure(fact_atoms.values(), grounded)
    if gold not in original or foil in original or not set(known) <= original:
        return None, 'candidate_atom_mismatch'
    encoded = {m: fn(prompt) for m, fn in encode.items()}
    graph = defaultdict(set)
    for edge in doc['edges']:
        graph[edge['target']].add(edge['source'])
    ancestors = set()
    frontier = list(graph[idx])
    while frontier:
        s = frontier.pop()
        if s not in ancestors:
            frontier.extend(graph[s])
            ancestors.add(s)

    def perturb(step, new):
        s = step['source_id']
        rule = rules.get(s)
        base = rule['conclusion'] if rule else facts[s]
        old = base['object']
        if old == new or old in {'something', 'someone'}:
            return None
        start = step['start']
        if rule:
            # Only edit the last matching token in the rendered consequent.
            boundary = max(step['text'].lower().rfind(' then '), step['text'].lower().rfind(' is '))
            if boundary >= 0:
                start += boundary
        edit = replace_span(prompt, start, step['end'], old, new)
        if edit is None:
            return None
        edited = edit_text(prompt, edit)
        spans = {m: token_audit(fn, encoded[m], edited) for m, fn in encode.items()}
        if None in spans.values():
            return None
        if rule:
            mod = {**rule, 'conclusion': {**base, 'object': new}}
            closure = deductive_closure(fact_atoms.values(), {**grounded, **ground_rules({s: mod}, names)})
        else:
            closure = deductive_closure({**fact_atoms, s: (*atom(base)[:2], new, base['polarity'])}.values(), grounded)
        if not set(known) <= closure:
            return None
        return {'step': step, 'edit': edit, 'tokens': spans, 'truth': (gold in closure, foil in closure)}

    flip = []
    controls = []
    vocab = defaultdict(set)
    for rec in [*facts.values(), *(r['conclusion'] for r in rules.values()), *(p for r in rules.values() for p in r['premises'])]:
        vocab[rec['relation']].add(rec['object'])
    for step in prefix_steps:
        if step['role'] == 'inference':
            continue
        sid = step['source_id']
        base = (rules[sid]['conclusion'] if sid in rules else facts[sid])
        if step['id'] in ancestors:
            values = {foil[2], *vocab[base['relation']]}
            for replacement in sorted(values - {'someone', 'something'}):
                candidate = perturb(step, replacement)
                if candidate and candidate['truth'] == (False, True):
                    flip.append(candidate)
        else:
            for replacement in sorted(vocab[base['relation']] - {'someone', 'something'}):
                candidate = perturb(step, replacement)
                if candidate and candidate['truth'] == (True, False):
                    controls.append(candidate)
    if not flip or not controls:
        return None, 'no_verified_flip' if not flip else 'no_verified_irrelevant'
    def score(pair):
        f, c = pair
        ds = [abs(f['tokens'][m][0] - c['tokens'][m][0]) for m in encode]
        widths = [abs(np.diff(f['tokens'][m])[0] - np.diff(c['tokens'][m])[0]) for m in encode]
        return (max(widths), max(ds), sum(ds), 0 if f['step']['id'] in graph[idx] else 1,
                f['step']['id'], c['step']['id'], f['edit'][2], c['edit'][2])
    best = min(((f, c) for f in flip for c in controls), key=score)
    if score(best)[0] > 0:
        return None, 'no_equal_token_width_control'
    f, c = best
    return dict(
        doc=doc['id'], step=idx, family=doc['family'], depth=doc['depth'], gold=probe['gold'],
        options=probe['options'], orig=prompt, flip_premise=edit_text(prompt, f['edit']),
        irrelevant_ctrl=edit_text(prompt, c['edit']), premise=f, irrelevant=c,
        premise_dist={m: len(encoded[m].ids) - f['tokens'][m][1] for m in encode},
        control_dist={m: len(encoded[m].ids) - c['tokens'][m][1] for m in encode},
        distance_mismatch=score(best)[1], immediate_edge=f['step']['id'] in graph[idx],
        target=doc['steps'][idx]['text'], flip_count=len(flip),
    ), 'eligible'


def main():
    tokenizer = {m: Tokenizer.from_file(str(path / 'tokenizer.json')) for m, path in BASE.items()}
    encode = {m: (lambda text, tok=tok: tok.encode(text, add_special_tokens=False)) for m, tok in tokenizer.items()}
    docs = content(ROOT / 'round1_data/proofwriter/panel.jsonl')
    by_doc = {row['id']: row for row in docs if row['split'] == 'holdout'}
    source = pq.read_table(ROOT / 'round1_data/proofwriter/source/owa-test.parquet').to_pylist()
    source = {row['id']: row for row in source}
    score = {}
    for model in BASE:
        rows = content(ROOT / 'round1_runs/proofwriter' / model / 'behavior.jsonl')
        score[model] = {(r['doc_id'], r['step_id']): r for r in rows if r['split'] == 'holdout'}
    eligible = defaultdict(list)
    audit = []
    for doc in by_doc.values():
        for probe in doc['probes']:
            key = doc['id'], probe['step_id']
            archived = {m: score[m][key] for m in BASE}
            verdicts = [r['correct'] for r in archived.values()]
            group = 'correct' if all(verdicts) else 'wrong' if not any(verdicts) else 'single_wrong'
            if group == 'single_wrong':
                continue
            pair, why = proof_pairs(doc, source[doc['source']['theory_id']], probe, encode)
            audit.append({'doc': key[0], 'step': key[1], 'depth': doc['depth'], 'family': doc['family'],
                          'group': group, 'eligibility': why,
                          'distance_mismatch': pair['distance_mismatch'] if pair else None})
            if pair:
                pair.update(group=group, round1={m: {
                    'choice': r['choice'], 'nll_sum': r['nll_sum'], 'token_counts': r['token_counts']}
                    for m, r in archived.items()})
                eligible[group].append(pair)
    if '--reaudit' in sys.argv:
        original = content(OUT / 'proofwriter_counterfactuals.jsonl')
        verified = {(r['doc'], r['step']): r for s in eligible.values() for r in s}
        failed = []
        selected = []
        for row in original:
            current = verified.get((row['doc'], row['step']))
            if current is None or any(row[k] != current[k] for k in ('orig','flip_premise','irrelevant_ctrl')):
                failed.append(row['id'])
            else:
                selected.append(row)
        invalid_matches = {r.get('match') for r in original if r['id'] in failed}
        for row in selected:
            if row.get('match') in invalid_matches:
                row.pop('match', None)
        save_jsonl(OUT / 'proofwriter_verified.jsonl', selected)
        save_csv(OUT / 'proofwriter_eligibility.csv', audit)
        print({'valid':len(selected),'excluded_from_preliminary_replay':failed},flush=True)
        return
    selected = []
    matches = []
    for depth in (2, 3, 5):
        wrong = [r for r in eligible['wrong'] if r['depth'] == depth]
        correct = [r for r in eligible['correct'] if r['depth'] == depth]
        if not (wrong and correct):
            continue
        cost = np.array([[max(abs(a['premise_dist'][m] - b['premise_dist'][m]) for m in BASE)
                          + 10 * int(a['doc'] == b['doc']) for b in correct] for a in wrong])
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            left, right = wrong[i], correct[j]
            label = f'D{depth}-{i:02}'
            matches.append(dict(match=label, depth=depth, wrong=left['doc'], wrong_step=left['step'],
                                correct=right['doc'], correct_step=right['step'],
                                max_distance_gap=max(abs(left['premise_dist'][m] - right['premise_dist'][m]) for m in BASE)))
            left['match'] = label
            right['match'] = label
            selected.extend((left, right))
    included = {(p['doc'], p['step']) for p in selected}
    selected.extend(p for p in eligible['wrong'] if (p['doc'], p['step']) not in included)
    for row in selected:
        row['id'] = f"{row['doc']}/{row['step']}"
    save_csv(OUT / 'proofwriter_eligibility.csv', audit)
    save_csv(OUT / 'proofwriter_matches.csv', matches)
    save_jsonl(OUT / 'proofwriter_counterfactuals.jsonl', selected)
    print({'audited': len(audit), 'eligible': {k: len(v) for k, v in eligible.items()},
           'selected': len(selected), 'matched': len(matches)}, flush=True)


if __name__ == '__main__':
    main()
