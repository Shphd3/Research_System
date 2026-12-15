#!/usr/bin/env python3
"""Build a versioned OpenThoughts metadata pilot from two checksum-verified shards."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import operator
from pathlib import Path
import re
from urllib.request import urlopen

import pyarrow.parquet as pq


REPO = 'open-thoughts/OpenThoughts-114k'
REVISION = 'bd093c3994fd54d2390985b66988ddf282a55eb6'
SHARDS = {
    'train-00000-of-00012.parquet': (95768353, 'dfd373528b936ce3a2d48014f84f22ed00029b8c0793d332f0b50416d9a2bbe3'),
    'train-00011-of-00012.parquet': (287053647, 'c70148144091b97b90e933a174412919b983dc84626eba1399d77b37866b8d10'),
}
SEED = 'round1-openthoughts-pilot-v1'
DOMAINS = {'math': 'math', 'code': 'code', 'physics': 'science'}
TRACE_LIMITS = {'math': 6200, 'code': 12500, 'science': 9500}
MATH_SPAN = re.compile(r'\\\[(.*?)\\\]|\\\((.*?)\\\)|\$\$(.*?)\$\$|(?<!\$)\$(?!\$)([^\n$]+)\$|`([^`\n]+)`', re.S)
PLAIN_EQUALITY = re.compile(r'(?<![\w\\*/+^])([A-Za-zα-ωΑ-Ω][\w₀-₉]{0,22}\s*=\s*[^\n,;]{1,120})')
PLAIN_LHS = re.compile(r'[-−+0-9.() *×/÷^]{3,95}$')
PLAIN_RHS = re.compile(r'\s*([-−+]?\d+(?:\.\d+)?)(?![\d.])')
BLOCK_BREAK = re.compile(r'\n[ \t]*\n+')
BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9(])')
INTRO = re.compile(r"(?i)^(?:okay|wait|hmm|right|let's see)\b[ ,.!?]*$")
USE = re.compile(r'\b(use|using|substitut\w*|plug\w*|comput\w*|calculat\w*|evaluat\w*|apply\w*|given|derive\w*|check\w*|result\w*|equal\w*|insert\w*|obtain\w*|follows? from|based on|leads to|depend\w*)\b', re.I)
DEFINE = re.compile(r'\b(?:let|denote|define|store|call|initialize|set)\s+(?:the\s+)?([A-Za-z][\w]*(?:[ -][A-Za-z][\w]*){0,4}?)\s+(?:to be|be|to|as)\b', re.I)
REFERRAL = re.compile(r'\b(?:this|that|these|those|the previous|the above|the computed)\s+(?:value|equation|formula|result|expression|array|sum|count|pair|product|ratio|variable|condition|method)\b', re.I)
GENERIC = {'a', 'b', 'c', 'i', 'j', 'n', 'm', 'x', 'y', 'z', 'input', 'output', 'answer', 'result', 'variable', 'count', 'case', 'value', 'solution', 'problem', 'equation', 'function', 'constant', 'array', 'sum', 'product'}
TEMPLATES = {
    'math': (
        ('geometry', r'angle|triangle|circle|radius|perimeter|polygon|coordinate|slope|rectangle|area|volume'),
        ('probability', r'probability|dice|probab|random|lottery|combinations|permutation'),
        ('integer', r'integer|divisib|modulo|remainder|factorial|greatest common|prime|multiple'),
        ('sequence', r'sequence|arithmetic progression|geometric progression|recurrence|series'),
        ('rates', r'percent|speed|ratio|rate|average|price|cost|dollars|minutes|hours'),
        ('calculus', r'derivative|integral|limit|differentiat|continuity|tangent'),
        ('algebra', r'polynomial|equation|quadratic|solve for|coefficient|roots|expression'),
        ('function', r'function|graph|domain|range|evaluate'),
    ),
    'science': (
        ('waves', r'wavelength|frequency|harmonic|oscillat|wave|diffraction|interference'),
        ('motion', r'velocity|acceleration|distance|collision|projectile|speed|momentum'),
        ('gravity', r'gravity|gravit|orbit|satellite|planet|tidal'),
        ('thermal', r'temperature|thermal|pressure|thermodynamic|entropy|ideal gas|heat'),
        ('circuits', r'circuit|voltage|current|resistance|electric|capacit|charge|magnet'),
        ('optics', r'optics|mirror|lens|refraction|reflection|photon'),
        ('forces', r'force|spring|energy|work|friction|torque|rotation'),
        ('quantum', r'quantum|particle|state|wavefunction|uncertainty'),
        ('relativity', r'relativ|black hole|spacetime|dilation|lorentz'),
    ),
    'code': (
        ('strings', r'string|character|alphabet|palindrome|substring|subsequence'),
        ('graph', r'graph|edge|vertex|vertices|path|tree|connected'),
        ('grid', r'matrix|grid|row|column|board'),
        ('array', r'array|sequence|sorted|element|list|permutation'),
        ('counting', r'count|ways|possib|combinations|queries'),
        ('arithmetic', r'numbers|integers|digits|divisib|factor|prime|modulo'),
        ('game', r'game|winner|play|players|round|turns'),
    ),
}
EXCLUDED = re.compile(r'\b(?:weapon|warhead|explosive|gunpowder|detonat\w*|missile|bomb|pathogen|virulen\w*|malware|credential|exploit\w*|ransomware)\b', re.I)
BINARY_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
NUMERIC_FORM = re.compile(r'^[-+−]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?$')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else stream_digest(stream)


def stream_digest(stream):
    hash_value = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        hash_value.update(chunk)
    return hash_value.hexdigest()


def sources(directory, download):
    directory.mkdir(parents=True, exist_ok=True)
    receipts = []
    for name, (size, checksum) in SHARDS.items():
        path = directory / name
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/metadata/{name}'
        if not path.is_file() and download:
            temporary = directory / f'{name}.download'
            with urlopen(url, timeout=90) as response, temporary.open('wb') as stream:
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    stream.write(chunk)
            if temporary.stat().st_size != size or file_digest(temporary) != checksum:
                raise ValueError(f'Upstream SHA256 or size check failed for {temporary}')
            temporary.replace(path)
        if path.stat().st_size != size or file_digest(path) != checksum:
            raise ValueError(f'Upstream SHA256 or size check failed for {path}')
        table = pq.ParquetFile(path)
        receipts.append({'path': str(path), 'url': url, 'bytes': size, 'sha256': checksum, 'rows': table.metadata.num_rows, 'schema': str(table.schema_arrow)})
    return receipts


def trim_span(text, begin, end):
    while begin < end and text[begin].isspace():
        begin += 1
    while end > begin and text[end - 1].isspace():
        end -= 1
    return begin, end


def operation(text, final):
    if final:
        return 'state_conclusion', 'last substantial trace block'
    for label, pattern in (
        ('verify_consistency', r'\b(?:check|verify|confirm|test|does (?:it|this) work)\w*\b'),
        ('compare_cases', r'\b(?:case|otherwise|compare|either|if|versus)\b'),
        ('implement_procedure', r'\b(?:loop|iterate|implementation|pseudocode|algorithm|return|append|scan)\w*\b'),
        ('substitute_values', r'\b(?:substitut|plug|insert)\w*\b'),
        ('derive_expression', r'\b(?:derive|rearrange|simplif|formula|equation|recurrence)\w*\b'),
        ('evaluate_quantity', r'\b(?:calculat|comput|evaluat|add|divid|multipli|sum|total|difference)\w*\b'),
        ('define_quantity', r'\b(?:let|denote|define|set up|given|assume|start with)\b'),
        ('infer_constraint', r'\b(?:have to|must|need to|constraint|therefore|so that|always|since)\b'),
    ):
        match = re.search(pattern, text, re.I)
        if match:
            return label, match.group()
    return 'explain_reasoning', 'substantial prose block'


def split_steps(trace):
    protected = [match.span() for match in MATH_SPAN.finditer(trace)]
    protected += [match.span() for match in re.finditer(r'```.*?```', trace, re.S)]
    boundaries = [0]
    for match in BLOCK_BREAK.finditer(trace):
        if not any(a < match.start() < b for a, b in protected):
            boundaries.append(match.end())
    boundaries.append(len(trace))
    spans = []
    for begin, end in zip(boundaries, boundaries[1:]):
        begin, end = trim_span(trace, begin, end)
        block = trace[begin:end]
        if not block or INTRO.fullmatch(block):
            continue
        if len(block) > 750:
            start = begin
            for match in BOUNDARY.finditer(block):
                cut = begin + match.end()
                if cut - start >= 300 and end - cut >= 90 and not any(a < cut < b for a, b in protected):
                    spans.append(trim_span(trace, start, cut))
                    start = cut
            spans.append(trim_span(trace, start, end))
        elif len(block.split()) <= 4 and not MATH_SPAN.search(block):
            if spans:
                spans[-1] = spans[-1][0], end
        else:
            spans.append((begin, end))
    steps = []
    for idx, (begin, end) in enumerate(spans):
        block = trace[begin:end]
        label, evidence = operation(block, idx == len(spans) - 1)
        steps.append({'id': idx, 'start': begin, 'end': end, 'text': block,
                      'operation': label, 'operation_evidence': evidence})
    return steps


def symbols(text):
    return [(next(group for group in match.groups() if group is not None), match)
            for match in MATH_SPAN.finditer(text)]


def compact_symbol(raw):
    return re.sub(r'\s|\\(?:left|right|,|!|;|quad)', '', raw).strip('.,:;')


def step_formulae(text):
    wrapped = symbols(text)
    formulae = [(compact_symbol(raw), raw.strip()) for raw, _ in wrapped]
    for match in PLAIN_EQUALITY.finditer(text):
        if any(marker.start() <= match.start() < marker.end() for _, marker in wrapped):
            continue
        raw = re.split(r'(?<=[.!?])\s|\s+(?:where|which|and|so|because|but|is)\b', match[1], maxsplit=1)[0].strip()
        rhs = raw.split('=', 1)[1].strip()
        if len(rhs) == 1 or re.search(r'[0-9+*/()^_×÷²³−-]', rhs):
            formulae.append((compact_symbol(raw), raw))
    return formulae


def definitions(text, formulae):
    found = {}
    for canonical, raw in formulae:
        if '=' in canonical:
            parts = canonical.split('=')
            lhs = parts[0]
            if re.fullmatch(r'(?:[A-Za-zα-ωΑ-Ω]|\\[A-Za-z]+)(?:_\{?[A-Za-z0-9]+\}?|[0-9₀-₉]+)?|[a-z][a-z_]{2,20}', lhs):
                valid = parts[-1] and lhs != parts[-1] and len(parts[-1]) <= 100
                if valid:
                    found[lhs] = raw.strip()
        elif re.fullmatch(r'[a-z][a-z_]{2,24}', canonical) and canonical not in GENERIC:
            if re.search(r'\b(?:let|denote|store|define|initialize|set)\b', text, re.I):
                found[canonical] = raw.strip()
    for match in DEFINE.finditer(text):
        term = match[1].strip().lower()
        if len(term) >= 4 and term not in GENERIC:
            found[term] = match[0]
    return found


def reference(needle, needle_evidence, step_text, formulae):
    mathematical = re.fullmatch(r'[A-Za-zα-ωΑ-Ω](?:[0-9₀-₉]+)?', needle)
    if mathematical:
        # Variables need a mathematical occurrence, rather than a prose letter.
        for compact, raw in formulae:
            if re.search(rf'(?<![A-Za-z\\]){re.escape(needle)}(?![A-Za-z])', compact) and compact != compact_symbol(needle_evidence):
                return raw.strip()
        return None
    if needle.startswith('\\') or '_' in needle:
        for compact, raw in formulae:
            if needle in compact and compact != compact_symbol(needle_evidence):
                return raw.strip()
        return None
    match = re.search(rf'(?<![\w]){re.escape(needle)}(?![\w])', step_text, re.I)
    if match:
        begin = max(0, match.start() - 50)
        return step_text[begin:match.end() + 50].strip()
    return None


def expression_reuses(source_formulae, target_formulae):
    for value, raw in source_formulae:
        if '=' not in value:
            continue
        lhs, rhs = value.split('=', 1)
        if len(rhs) < 4 or len(rhs) > 100 or rhs == lhs:
            continue
        escaped_rhs = re.escape(rhs)
        for key, literal in target_formulae:
            matched = re.search(rf'(?<![0-9.]){escaped_rhs}(?![0-9.])', key)
            if key != value and matched and re.search(r'[-+*/^=]|\\(?:frac|times|cdot)', key):
                return f'{raw.strip()} → {literal.strip()}'
    return None


def dependency_edges(steps):
    formulae = [step_formulae(step['text']) for step in steps]
    by_step = [definitions(step['text'], values) for step, values in zip(steps, formulae)]
    edges = []
    for target_id in range(1, len(steps)):
        target = steps[target_id]['text']
        if not USE.search(target) and not REFERRAL.search(target):
            continue
        candidates = {}
        intervening = set()
        for source_id in range(target_id - 1, -1, -1):
            for term, evidence in by_step[source_id].items():
                if term in intervening:
                    continue
                hit = reference(term, evidence, target, formulae[target_id])
                if hit and term not in by_step[target_id]:
                    candidates.setdefault(source_id, (2, 'defined_quantity_reuse', f'{evidence} → {hit}'))
                intervening.add(term)
            reused = expression_reuses(formulae[source_id], formulae[target_id])
            if reused and USE.search(target):
                candidates[source_id] = (3, 'derived_expression_reuse', reused)
        for source_id, (_, kind, evidence) in sorted(candidates.items(), key=lambda item: (item[1][0], item[0]), reverse=True)[:2]:
            edges.append({'source': source_id, 'target': target_id, 'kind': kind, 'evidence': evidence})
    return sorted(edges, key=lambda edge: (edge['target'], edge['source']))


def normalize_expression(text):
    text = text.strip().replace('−', '-').replace('×', '*').replace('÷', '/')
    text = re.sub(r'\\(?:frac|dfrac|tfrac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'(\1)/(\2)', text)
    text = text.replace('\\times', '*').replace('\\cdot', '*').replace('\\div', '/').replace('^', '**')
    text = re.sub(r'\\(?:left|right|,|!)', '', text).replace('{', '(').replace('}', ')')
    return text.strip()


def compute_number(raw):
    expression = normalize_expression(raw)
    if not re.fullmatch(r'[0-9.\s()+\-*/]{1,100}', expression):
        return None

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (b.denominator != 1 or abs(b) > 8 or abs(a) > 10**6):
                raise ValueError('bounded scalar exponent')
            value = BINARY_OPS[type(node.op)](a, int(b) if isinstance(node.op, ast.Pow) else b)
            if abs(value) > 10**15:
                raise ValueError('bounded scalar value')
            return value
        raise ValueError('unsupported arithmetic expression')

    try:
        return visit(ast.parse(expression, mode='eval').body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None


def answer_options(gold, seed):
    direction = (-1, 1)[int(seed[2:4], 16) % 2]
    if re.fullmatch(r'-?\d+', gold):
        value = int(gold)
        stride = max(1, min(50, abs(value) // 10))
        wrong = value + stride * direction
        candidates = [gold, str(wrong)]
    elif re.fullmatch(r'-?\d+\.\d+', gold):
        decimals = len(gold.rsplit('.', 1)[1])
        unit = Decimal(1).scaleb(-decimals)
        value = Decimal(gold)
        wrong = value + unit * direction
        candidates = [gold, f'{wrong:.{decimals}f}']
    elif (numbers := re.fullmatch(r'(-?\d+)/(\d+)', gold)) and int(numbers[2]) > 1:
        numerator, denominator = map(int, numbers.groups())
        candidates = [gold, f'{numerator + direction}/{denominator}']
    elif gold.casefold() in {'yes', 'no'}:
        wrong = 'yes' if gold.casefold() == 'no' else 'no'
        if gold.isupper():
            wrong = wrong.upper()
        elif gold.istitle():
            wrong = wrong.title()
        candidates = [gold, wrong]
    else:
        return None
    candidates = [' ' + option for option in candidates]
    if int(seed[:2], 16) % 2:
        candidates.reverse()
        return candidates, 1
    return candidates, 0


def exact_arithmetic_probes(text, steps, seed):
    probes = []
    for step in steps:
        candidates = []
        for expression, raw_match in symbols(step['text']):
            parts = expression.split('=')
            if len(parts) < 2:
                continue
            lhs, printed = parts[-2].strip(), parts[-1].strip().rstrip('.,;')
            candidates.append((raw_match.start() + raw_match[0].rfind('=') + 1, lhs, printed))
        for delimiter in re.finditer('=', step['text']):
            index = delimiter.start()
            lhs = PLAIN_LHS.search(step['text'][max(0, index - 95):index])
            rhs = PLAIN_RHS.match(step['text'], index + 1)
            if lhs and rhs:
                candidates.append((index + 1, lhs[0].strip(), rhs[1].replace('−', '-')))
        for local_end, lhs, printed in sorted(candidates):
            if not re.search(r'\d\s*(?:[/*+\-^]|\\(?:times|frac|cdot|div))|\\(?:frac|dfrac)', lhs):
                if not re.search(r'[×÷−]', lhs):
                    continue
            if not NUMERIC_FORM.fullmatch(printed):
                continue
            observed = compute_number(printed)
            if observed is None or compute_number(lhs) != observed:
                continue
            prefix_end = step['start'] + local_end
            if printed in text[max(0, prefix_end - 100):prefix_end].split():
                continue
            answer = answer_options(printed, digest(f'{seed}:{step["id"]}'.encode()))
            if not answer:
                continue
            options, gold = answer
            probes.append({'step_id': step['id'], 'prompt': text[:prefix_end], 'options': options,
                           'gold': gold, 'kind': 'verified_arithmetic_continuation', 'prefix_end': prefix_end,
                           'verification': {'expression': lhs, 'published_value': printed,
                                            'computed_fraction': str(observed)}})
            break
    return probes


def code_probe(row, steps, seed):
    try:
        tests = json.loads(row['test_cases'] or '{}')
    except (ValueError, TypeError):
        return None
    options_rows = []
    for idx, (inputs, expected) in enumerate(zip(tests.get('inputs', []), tests.get('outputs', []))):
        if not isinstance(inputs, str) or not isinstance(expected, str):
            continue
        inputs, expected = inputs.strip(), expected.strip()
        if not inputs or len(inputs) > 180:
            continue
        answer = answer_options(expected, digest(f'{seed}:{idx}'.encode()))
        if not answer:
            continue
        normalized_problem = ' '.join(row['problem'].split())
        presented = ' '.join(inputs.split()) in normalized_problem
        options_rows.append((presented, len(inputs), idx, inputs, expected, answer))
    if not options_rows:
        return None
    present, _, idx, inputs, expected, (options, target) = min(options_rows)
    prompt = f'Problem:\n{row["problem"].strip()}\n\nGiven this test input:\n{inputs}\n\nExpected output:'
    return {'step_id': steps[-1]['id'], 'prompt': prompt, 'options': options, 'gold': target,
            'kind': 'separate_published_code_test_readout', 'prefix_end': None,
            'verification': {'test_index': idx, 'input': inputs, 'published_output': expected,
                             'input_in_problem': present}}


def final_math_probe(row, steps, text, seed):
    reference = row['ground_truth_solution'] or ''
    solution = row['deepseek_solution'] or ''
    ref = re.findall(r'\\boxed\{([-+]?\d+(?:\.\d+)?)\}', reference)
    answers = re.findall(r'\\boxed\{([-+]?\d+(?:\.\d+)?)\}', solution)
    if not ref or not answers or compute_number(ref[-1]) != compute_number(answers[-1]):
        return None
    numeric = answers[-1]
    matching = re.compile(rf'(?<![A-Za-z.\d]){re.escape(numeric)}(?![A-Za-z.\d])')
    last = steps[-1]
    if not matching.search(last['text']):
        return None
    cut = next((step['start'] for step in steps if matching.search(step['text'])), last['start'])
    answer = answer_options(numeric, seed)
    if answer is None:
        return None
    options, gold = answer
    return {'step_id': last['id'], 'prompt': text[:cut].rstrip() + '\n\nFinal numerical answer:', 'options': options,
            'gold': gold, 'kind': 'separate_reference_math_conclusion_readout', 'prefix_end': cut,
            'verification': {'ground_truth_boxed': ref[-1], 'published_trace_boxed': numeric}}


def family_key(row, domain):
    body = row['problem'].lower()
    subject = next((label for label, pattern in TEMPLATES[domain] if re.search(pattern, body)), 'other')
    return f'{domain}:{row["source"]}:{subject}'


def fingerprint(problem):
    words = re.findall(r'[a-z]+|\d+', problem.lower())
    words = ['#' if word.isnumeric() else word for word in words]
    return set(zip(words, words[1:], words[2:], words[3:]))


def similarity(a, b):
    return len(a & b) / max(1, len(a | b))


def candidate(row, shard, row_index):
    domain = DOMAINS.get(row['domain'])
    trace = row['deepseek_reasoning'] or ''
    problem = row['problem'] or ''
    if not (domain and 500 <= len(trace) <= TRACE_LIMITS[domain] and 35 <= len(problem) <= 4000):
        return None
    if EXCLUDED.search(problem) or EXCLUDED.search(trace):
        return None
    steps = split_steps(trace)
    if not (4 <= len(steps) <= 44):
        return None
    edges = dependency_edges(steps)
    if len(edges) < 2 or not any(edge['target'] - edge['source'] >= 2 for edge in edges):
        return None
    prefix = f'Problem:\n{problem}\n\nReasoning:\n'
    text = prefix + trace
    for step in steps:
        step['start'] += len(prefix)
        step['end'] += len(prefix)
    case_id = f'ot114k-{shard[6:11]}-{row_index:05d}'
    seed = digest(f'{SEED}:{case_id}'.encode())
    probes = exact_arithmetic_probes(text, steps, seed)
    if domain == 'code':
        conclusion = code_probe(row, steps, seed)
    elif domain == 'math':
        conclusion = final_math_probe(row, steps, text, seed)
    else:
        conclusion = None
    if conclusion is not None:
        probes.append(conclusion)
    return {'id': case_id, 'dataset': 'openthoughts', 'domain': domain,
            'upstream_domain': row['domain'], 'upstream_source': row['source'],
            'family': family_key(row, domain), 'text': text, 'problem': problem, 'trace_start': len(prefix),
            'steps': steps, 'edges': edges, 'probes': probes, 'source_file': shard, 'row_in_shard': row_index,
            'source_revision': REVISION}


def extract(verified_sources):
    found = []
    columns = ['domain', 'source', 'problem', 'deepseek_reasoning', 'deepseek_solution', 'ground_truth_solution', 'test_cases']
    for file in map(lambda receipt: Path(receipt['path']), verified_sources):
        source = pq.ParquetFile(file)
        row_start = 0
        for group in range(source.num_row_groups):
            table = source.read_row_group(group, columns=columns)
            for idx, row in enumerate(table.to_pylist()):
                item = candidate(row, file.name, row_start + idx)
                if item:
                    found.append(item)
            row_start += len(table)
    return found


def choose(candidates):
    by_family = defaultdict(list)
    for item in candidates:
        by_family[item['family']].append(item)
    for options in by_family.values():
        options.sort(key=lambda item: (
            not any(p['kind'].startswith('separate_') for p in item['probes']),
            not bool(item['probes']),
            digest(f'{SEED}:{item["id"]}'.encode()),
        ))
    selected = []
    fingerprints = []
    groups = {}
    for domain in DOMAINS.values():
        families = [name for name in by_family if name.startswith(domain + ':')]
        families.sort(key=lambda name: digest(f'{SEED}:{name}'.encode()))
        if domain == 'code':
            partitions = {name: 'discovery' if ':taco:' in name else 'holdout' for name in families}
        else:
            partitions = {name: ('discovery', 'holdout')[idx % 2] for idx, name in enumerate(families)}
        groups.update(partitions)
        for split in ('discovery', 'holdout'):
            eligible = [name for name in families if partitions[name] == split]
            entries = 0
            for _ in range(5):
                for family in eligible:
                    while by_family[family]:
                        item = by_family[family].pop(0)
                        fp = fingerprint(item['problem'])
                        if max((similarity(fp, old) for old in fingerprints), default=0) >= 0.68:
                            continue
                        fingerprints.append(fp)
                        selected.append({**item, 'split': split})
                        entries += 1
                        break
                    if entries == 5:
                        break
                if entries == 5:
                    break
            if entries != 5:
                raise ValueError(f'{domain}/{split} eligibility only supports {entries} cases')
    return selected, groups


def validate(rows):
    for item in rows:
        text = item['text']
        ids = {step['id'] for step in item['steps']}
        for step in item['steps']:
            if text[step['start']:step['end']] != step['text']:
                raise ValueError(f"Span mismatch for {item['id']}")
        if any(edge['source'] not in ids or edge['target'] not in ids or edge['source'] >= edge['target'] or not edge['evidence'] for edge in item['edges']):
            raise ValueError(f"Invalid dependency edge for {item['id']}")
        for probe in item['probes']:
            if probe['step_id'] not in ids or not 0 <= probe['gold'] < len(probe['options']):
                raise ValueError(f"Invalid probe for {item['id']}")
            if probe['kind'] == 'verified_arithmetic_continuation' and text[:probe['prefix_end']] != probe['prompt']:
                raise ValueError(f"Noncausal arithmetic prefix for {item['id']}")
    if len(rows) != 30 or len({r['id'] for r in rows}) != 30:
        raise ValueError('Expected 30 distinct rows')
    for side in ('discovery', 'holdout'):
        counts = Counter(r['domain'] for r in rows if r['split'] == side)
        if counts != dict.fromkeys(DOMAINS.values(), 5):
            raise ValueError(f'Unexpected {side} counts: {counts}')
    if {r['family'] for r in rows if r['split'] == 'discovery'} & {r['family'] for r in rows if r['split'] == 'holdout'}:
        raise ValueError('Families overlap between discovery and holdout')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    receipts = sources(args.output_dir / 'source', args.download)
    candidates = extract(receipts)
    candidate_counts = Counter(item['family'] for item in candidates)
    panel, partitions = choose(candidates)
    validate(panel)
    payload = ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in panel).encode()
    panel_path = args.output_dir / 'panel.jsonl'
    with panel_path.open('xb') as stream:
        stream.write(payload)
    with (args.output_dir / 'edge_review.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('id','domain','family','split','source_step','target_step','rule','evidence','source_text','target_text'))
        for item in panel:
            for edge in item['edges']:
                writer.writerow((item['id'],item['domain'],item['family'],item['split'],edge['source'],edge['target'],
                                 edge['kind'],edge['evidence'],item['steps'][edge['source']]['text'],item['steps'][edge['target']]['text']))
    manifest = {
        'dataset': REPO, 'upstream_revision': REVISION, 'configuration': 'metadata', 'upstream_split': 'train',
        'source_files': receipts, 'selection_seed': SEED, 'panel_sha256': digest(payload),
        'eligibility': 'Actual publisher reasoning of at least 500 chars, 4-44 substantial blocks, ≥2 auditable formula/definition edges, ≥1 nonadjacent edge, benign problems. Science restricted to physics.',
        'trace_char_limits_by_domain': TRACE_LIMITS,
        'grouping': 'Subject template + source groups are disjoint. Code additionally holds out Codeforces from TACO. Across the selected panel remove problem pairs with normalized token-4-gram Jaccard ≥0.68.',
        'candidate_family_counts': dict(candidate_counts), 'family_assignments': partitions,
        'domain_counts': dict(Counter(item['domain'] for item in panel)),
        'split_counts': dict(Counter(item['split'] for item in panel)),
        'probe_counts': dict(Counter(p['kind'] for item in panel for p in item['probes'])),
        'step_counts': dict(Counter(item['domain'] for item in panel for _ in item['steps'])),
        'edge_counts': dict(Counter(item['domain'] for item in panel for _ in item['edges'])),
        'scope': 'Pilot of selected teacher traces and rule-derived edges. Neither inferred edges nor science statements are human gold. Missing final references stay unscored. An exact arithmetic probe checks only its numeric equality. A separate code test/checkpoint probe is not a trace error.',
    }
    with (args.output_dir / 'panel_manifest.json').open('x') as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps({key: manifest[key] for key in ('domain_counts','split_counts','step_counts','edge_counts','probe_counts','panel_sha256')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
