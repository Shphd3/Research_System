"""Sample local natural traces, and mine independently readable constraint probes."""
from collections import Counter, defaultdict
import re

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from proof_cases import BASE, ROOT, OUT, content, edit_text, save_jsonl, token_audit
from openthoughts_panel import (DOMAINS, EXCLUDED, SHARDS, TRACE_LIMITS, candidate, digest,
                                family_key, file_digest, fingerprint, similarity)

# Simple literal constraints with a unique raw identifier, including signed bounds.
REL = re.compile(r'(?<![A-Za-z0-9_])([A-Za-z](?:_[A-Za-z0-9]|[a-zA-Z]{0,6})?)\s*'
                 r'(\\leq?|\\geq?|<=|>=|≤|≥|(?<![<=])=(?!=)|<|>)\s*'
                 r'([-+−]?\d{1,5}(?:\.\d{1,5})?)(?![\d.])')
ALIASES = {'\\le': '<=', '\\leq': '<=', '≤': '<=',
           '\\ge': '>=', '\\geq': '>=', '≥': '>='}
TRIGGERS = re.compile(r'given|initial|condition|bound|limit|case|assum|constraint|only|start|capacity|must|known|restrict', re.I)


def constraints(doc, tokenizers):
    problem_len = len('Problem:\n' + doc['problem'])
    text = doc['text']
    givens = defaultdict(list)
    original_matches = list(REL.finditer(text[:problem_len]))
    for item in original_matches:
        name, op, value = item.groups()
        givens[name, ALIASES.get(op, op)].append(item)
    rows = []
    for step in doc['steps'][1:]:
        for match in REL.finditer(text, step['start'], step['end']):
            name, op, value = match.groups()
            exact = givens.get((name, ALIASES.get(op, op)), [])
            if len(exact) != 1 or exact[0][3] != value:
                continue
            source = exact[0]
            if re.search(r'\S', text[match.end():match.end()+1]) and text[match.end():match.end()+1] in '^*/':
                continue
            prefix = text[:match.start(3)]
            alternatives = re.findall(r'\d+', value)
            if not alternatives:
                continue
            nearest = [p for p in REL.finditer(prefix, problem_len)
                       if p[1] == name and p[3] == value]
            # Recent repetitions provide a nearer possible path to the answer.
            if nearest:
                continue
            if not TRIGGERS.search(text[max(step['start'], match.start()-110):match.start()]) and op == '=':
                continue
            if '.' not in value and value.lstrip('-+−') == '0':
                alt = value.replace('0', '1')
            else:
                alt = value[:-1] + str((int(value[-1])+1) % 10)
            if alt == value:
                continue
            options = [value, alt]
            encoded = {m: fn(prefix) for m, fn in tokenizers.items()}
            flip = (*source.span(3), alt)
            flipped = edit_text(prefix, flip)
            premise = {m: token_audit(fn, encoded[m], flipped) for m, fn in tokenizers.items()}
            if None in premise.values():
                continue
            distances = {m: len(encoded[m].ids) - p[1] for m, p in premise.items()}
            if min(distances.values()) < 50:
                continue
            controls = []
            for distractor in original_matches:
                if distractor == source or distractor[1] == name or distractor[3] == value:
                    continue
                other = distractor[3]
                new = other[:-1] + str((int(other[-1])+1) % 10)
                edit = (*distractor.span(3), new)
                changed = edit_text(prefix, edit)
                tok = {m: token_audit(fn, encoded[m], changed) for m, fn in tokenizers.items()}
                if None in tok.values() or any(np.diff(tok[m])[0] != np.diff(premise[m])[0] for m in tok):
                    continue
                gap = max(abs(tok[m][0] - premise[m][0]) for m in tok)
                controls.append((gap, distractor.start(), changed, tok, distractor.group(), edit))
            choice = min(controls) if controls else None
            row = dict(id=f"{doc['id']}/{step['id']}/{match.start(3)}", doc=doc['id'],
                       step=step['id'], family=doc['family'], domain=doc['domain'], split=doc['split'],
                       target=step['text'], decision_span=match.span(3), options=options, gold=0,
                       group='natural_constraint_candidate', orig=prefix, flip_premise=flipped,
                       premise=dict(tokens=premise, text=source.group(), source_span=source.span(), edit=flip),
                       premise_dist=distances, evidence='unique_literal_recall',
                       irrelevant_ctrl=choice[2] if choice else prefix,
                       control_status='distinct_constraint_candidate' if choice else 'missing',
                       distance_mismatch=choice[0] if choice else None)
            if choice:
                row['irrelevant'] = dict(tokens=choice[3], text=choice[4], edit=choice[5])
            rows.append(row)
    return rows


def mine_panel():
    q = ROOT / 'round1_openthoughts/source'
    old = {r['id'] for r in content(ROOT / 'round1_openthoughts/panel.jsonl')}
    selected = []
    manifest = []
    previous = []
    pool = defaultdict(list)
    counts = Counter()
    for path in sorted(q.glob('*.parquet')):
        size, sha = SHARDS[path.name]
        verified = file_digest(path)
        if path.stat().st_size != size or verified != sha:
            raise ValueError(f'Shard verification failed {path}')
        file = pq.ParquetFile(path)
        offset = 0
        fields = ['domain', 'source', 'problem', 'deepseek_reasoning', 'deepseek_solution', 'ground_truth_solution', 'test_cases']
        for batch in file.iter_batches(batch_size=192, columns=fields):
            for num, item in enumerate(batch.to_pylist(), offset):
                domain = DOMAINS.get(item['domain'])
                text = item['deepseek_reasoning'] or ''
                problem = item['problem'] or ''
                if not domain or not 500 <= len(text) <= TRACE_LIMITS[domain] or not 35 <= len(problem) <= 4000:
                    continue
                identifier = f'ot114k-{path.name[6:11]}-{num:05d}'
                if identifier in old or EXCLUDED.search(problem) or EXCLUDED.search(text):
                    continue
                name = family_key(item, domain)
                bound = [m for m in REL.finditer(problem)
                         if m[2] != '=' and re.search(r'(?<![A-Za-z0-9_])' + re.escape(m[1]) + r'\s*', text)]
                counts[domain] += 1
                pool[name].append(((-len(bound), digest(('E02:' + identifier).encode())), path.name, num, item))
            offset += batch.num_rows
        manifest.append(dict(path=str(path), sha256=verified, rows=offset))
    for domain in DOMAINS.values():
        names = sorted([k for k in pool if k.startswith(domain + ':')], key=lambda k: digest(('E02:' + k).encode()))
        if domain == 'code':
            splits = {k: 'discovery' if ':taco:' in k else 'holdout' for k in names}
        else:
            splits = {k: ('discovery', 'holdout')[i % 2] for i, k in enumerate(names)}
        for name in names:
            pool[name].sort(key=lambda a: a[0])
        for split in ('discovery', 'holdout'):
            group = [k for k in names if splits[k] == split]
            queues = {k: iter(pool[k]) for k in group}
            n = 0
            while n < 15 and group:
                used = []
                for name in group:
                    for _, file, num, raw in queues[name]:
                        fp = fingerprint(raw['problem'])
                        if max((similarity(fp, x) for x in previous), default=0) >= .68:
                            continue
                        row = candidate(raw, file, num)
                        if row:
                            row['split'] = split
                            selected.append(row)
                            previous.append(fp)
                            used.append(name)
                            n += 1
                            break
                    if n >= 15:
                        break
                group = used
            if n != 15:
                raise ValueError(f'{domain}/{split}: only {n}')
    def validate_structure(rows):
        for doc in rows:
            spans = doc['steps']
            if any(doc['text'][s['start']:s['end']] != s['text'] for s in spans):
                raise ValueError(doc['id'])
            if any(e['source'] >= e['target'] for e in doc['edges']):
                raise ValueError(doc['id'])
    validate_structure(selected)
    return selected, manifest, counts


def main():
    import json
    rows, inputs, eligible = mine_panel()
    tok = {m: Tokenizer.from_file(str(path / 'tokenizer.json')) for m, path in BASE.items()}
    enc = {m: (lambda text, t=t: t.encode(text, add_special_tokens=False)) for m, t in tok.items()}
    probes = [p for row in rows for p in constraints(row, enc)]
    save_jsonl(OUT / 'openthoughts90.jsonl', rows)
    save_jsonl(OUT / 'openthoughts_literal_candidates.jsonl', probes)
    manifest = dict(inputs=inputs, eligible=eligible,
                    counts={f'{x}/{y}': sum(r['domain'] == x and r['split'] == y for r in rows)
                            for x in DOMAINS.values() for y in ('discovery', 'holdout')},
                    probes=len(probes), distinct_control=sum(r['control_status'] != 'missing' for r in probes),
                    families=sorted({r['family'] for r in rows}))
    (OUT / 'openthoughts90_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(manifest, flush=True)


if __name__ == '__main__':
    main()
