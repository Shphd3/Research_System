"""Generate fixed entity-binding panels and evaluate L9 donor interventions."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from v6score import load_net
from value_quant import make_plan, move_plan, quant_forward


PERSONS = 'Mike John Alex Tom Jack Mark David Paul Kate Mary Sue Jane Sam Lucy Alice Bob Anna Emma Ben Kim Dan Matt Beth Joe Jim Chris Michael Sarah James Peter Harry Henry George Max Jake Gary'.split()
COLORS = 'red blue green white black orange pink gold gray brown yellow purple'.split()
FILLER = ' The list is printed in the book.'
ARMS = ('native', 'K', 'F', 'KF', 'V0', 'direct', 'matrix')
LENGTHS = ('short', 'long')
CASE_ORDER = ((False, False), (False, True), (True, False), (True, True))


def groups():
    rng = np.random.default_rng(1220)
    names = np.stack([rng.permutation(PERSONS) for _ in range(4)]).reshape(-1, 2)
    colors = np.stack([rng.permutation(COLORS) for _ in range(12)]).reshape(-1, 2)
    return names, colors


def prompt(first, second, a, b, asked, repeats):
    text = f'A list of colors.\nThe color for {first} is '
    i = len(text)
    text += f'{a}.\nThe color for {second} is '
    j = len(text)
    text += f'{b}.' + FILLER * repeats + '\n'
    query = len(text)
    text += f'The color for {asked} is'
    names_at = (text.index(first), text.index(second, i + len(a)), text.index(asked, query))
    spans = tuple((start, start + len(word), word) for start, word in
                  zip((*names_at, i, j), (first, second, asked, a, b), strict=True))
    return text, spans, query


class PanelTokenizer:
    def __init__(self, tokenizer, remap=None):
        self.tokenizer = tokenizer
        self.remap = remap
        self.unknown = 50256 if remap is None else 0
        self.words = {}
        for word in (*PERSONS, *COLORS):
            (raw,) = tokenizer.encode(' ' + word, add_special_tokens=False).ids
            token = raw if remap is None else int(remap[raw])
            if token == self.unknown:
                raise ValueError(f'Unknown standalone token for {word!r}')
            self.words[word] = token
        if len(set(self.words[word] for word in PERSONS)) != len(PERSONS):
            raise ValueError('Person names must have distinct token IDs')
        if len(set(self.words[word] for word in COLORS)) != len(COLORS):
            raise ValueError('Colors must have distinct token IDs')

    def encode(self, text, spans, query):
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        ids = np.asarray(encoded.ids, dtype=np.int64)
        shift = int(self.remap is not None)
        if shift:
            ids = self.remap[np.concatenate((np.array([2]), ids))].astype(np.int64)
        positions = []
        for start, end, word in spans:
            (position,) = (idx + shift for idx, (left, right) in enumerate(encoded.offsets)
                           if left < end and right > start)
            if ids[position] != self.words[word]:
                raise ValueError(f'Unexpected in-context token for {word!r} in {text!r}')
            positions.append(position)
        if any(ids[idx + shift] == self.unknown for idx, (_, right) in enumerate(encoded.offsets)
               if right > query):
            raise ValueError(f'Unknown query token in {text!r}')
        return ids, positions[-2], positions[-1]


def cases(names, colors, repeats):
    return [prompt(B if reverse else A, A if reverse else B, a, b, B if ask_b else A, repeats)
            for (A, B), (a, b) in zip(names, colors, strict=True) for reverse, ask_b in CASE_ORDER]


def encode_cases(codec, examples):
    return [codec.encode(*example) for example in examples]


def store_cases(panel, name, examples, encoded, group_count):
    ids, i, j = zip(*encoded, strict=True)
    ids = np.stack(ids).reshape(group_count, 4, -1)
    i = np.asarray(i).reshape(group_count, 4)
    j = np.asarray(j).reshape(group_count, 4)
    for pos in (i, j):
        np.testing.assert_array_equal(pos, np.broadcast_to(pos[:, :1], pos.shape),
                                      err_msg=f'{name} cue positions must match within each four-question group')
    panel[name] = ids
    panel[f'{name}_i'], panel[f'{name}_j'] = i, j
    panel[f'{name}_text'] = np.asarray([example[0] for example in examples]).reshape(group_count, 4)


def build_panels(codecs):
    names, colors = groups()
    count = len(names)
    short = cases(names, colors, 0)
    short_encoded = {size: encode_cases(codec, short) for size, codec in codecs.items()}
    for repeats in sorted(range(1, 512), key=lambda n: (abs(n - 36), n)):
        long = cases(names, colors, repeats)
        long_encoded = {size: encode_cases(codec, long) for size, codec in codecs.items()}
        if all(len(ids) <= 511 and len(ids) - 1 - max(i, j) > 256
               for encoded in long_encoded.values() for ids, i, j in encoded):
            break
    else:
        raise ValueError('No common filler length satisfies both tokenizers')

    reverse, ask_b = np.asarray(CASE_ORDER, dtype=np.bool_).T
    asked = names[:, ask_b.astype(np.int64)]
    panels = {}
    for size, codec in codecs.items():
        a = np.array([codec.words[word] for word in colors[:, 0]])[:, None]
        b = np.array([codec.words[word] for word in colors[:, 1]])[:, None]
        panel = {
            'a': np.broadcast_to(a, (count, 4)), 'b': np.broadcast_to(b, (count, 4)),
            'asked': asked, 'asked_id': np.array([[codec.words[word] for word in group] for group in asked]),
            'order_b_first': np.broadcast_to(reverse, (count, 4)),
            'query_is_b': np.broadcast_to(ask_b, (count, 4)),
            'correct_is_b': np.broadcast_to(reverse ^ ask_b, (count, 4)),
            'persons': names, 'colors': colors, 'filler_repeats': np.asarray(repeats),
        }
        store_cases(panel, 'short', short, short_encoded[size], count)
        store_cases(panel, 'long', long, long_encoded[size], count)
        panels[size] = panel
    return panels


def cue_values(tensor, positions, rows):
    return tensor[rows[:, None], :, positions]


def cue_swap(k, values, positions, donor, side, d):
    """Copy only the two cue positions from the paired donor at the same positions."""
    rows = torch.arange(len(k), device=k.device)
    if 'K' in side:
        changed_k = k.clone()
        changed_k[rows[:, None], :, positions] = cue_values(k, positions[donor], donor)
    else:
        changed_k = k
    if side in ('F', 'KF', 'V0'):
        lane = slice(0, d) if side == 'V0' else slice(d, None)
        changed_v = values.clone()
        changed_v[rows[:, None], :, positions, lane] = cue_values(values[..., lane], positions[donor], donor)
    else:
        changed_v = values
    return changed_k, changed_v


def cue_attention(q, k, positions):
    keys = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    scores = torch.einsum('bhd,bhtd->bht', q[:, :, -1], keys) * (q.shape[-1] ** -0.5)
    weights = scores.softmax(dim=-1)
    return weights.gather(-1, positions[:, None, :].expand(-1, q.shape[1], -1))


def final_read(net, ids, read):
    previous = net.attention_transform

    def attention(loop, q, k, values, mask, window, native):
        if loop == 9:
            return read(q, k, values, mask, native)
        return native(q, k, values, mask)

    try:
        net.attention_transform = attention
        return net(ids)[:, -1, :].contiguous()
    finally:
        net.attention_transform = previous


@torch.inference_mode()
def measure(net, ids, positions, a, b, correct_is_b, plans):
    """Score a batch of consecutive four-question groups; all model inputs are fixed."""
    rows = torch.arange(len(ids), device=ids.device)
    donor = rows.reshape(-1, 4)[:, [2, 3, 0, 1]].flatten()
    torch.testing.assert_close(positions, positions[donor], rtol=0, atol=0)
    original = {}

    def capture(q, k, values, mask, native):
        original['k'], original['values'] = k, values
        original['mass'] = cue_attention(q, k, positions)
        return native(q, k, values, mask)

    baseline = final_read(net, ids, capture)
    v0 = original['values'][..., :net.dh]
    v0_error = (cue_values(v0, positions, rows) - cue_values(v0, positions[donor], donor)).abs().amax(dim=(1, 2, 3))
    if torch.count_nonzero(v0_error):
        raise AssertionError(f'Same-color V0 donor differs by up to {v0_error.max().item():.9g}')

    def perturb(side):
        k_swap, v_swap = cue_swap(original['k'], original['values'], positions, donor, side, net.dh)

        def read(q, k, values, mask, native):
            return native(q, k_swap, v_swap, mask)

        return final_read(net, ids, read)

    logits = [baseline, *(perturb(side) for side in ARMS[1:5])]
    for mode in ('direct', 'matrix'):
        logits.append(quant_forward(net, ids, plans[mode])[:, -1, :].contiguous())
    logits = torch.stack(logits, dim=1)
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Non-finite logits in binding evaluation')
    a_logit, b_logit = logits[rows, :, a], logits[rows, :, b]
    correct = torch.where(correct_is_b[:, None], b_logit, a_logit)
    wrong = torch.where(correct_is_b[:, None], a_logit, b_logit)
    margin = correct - wrong
    return {'margin': margin, 'correct_prob': (correct - logits.logsumexp(dim=-1)).exp(),
            'pair_correct_prob': margin.sigmoid(), 'hit': (b_logit > a_logit) == correct_is_b[:, None],
            'ai': original['mass'][..., 0], 'aj': original['mass'][..., 1], 'v0_max_error': v0_error}


@torch.inference_mode()
def evaluate(net, panel, plans, batch, device='cuda'):
    # Arm metrics have axes length, group, question, arm. Attention uses Q head instead of arm.
    # V0 error has axes length, group, question. Query order is CASE_ORDER for every group.
    per_length = []
    for name in LENGTHS:
        ids = panel[name]
        pieces = {}
        for start in range(0, len(ids), batch):
            block = slice(start, start + batch)
            tokens = torch.as_tensor(ids[block].reshape(-1, ids.shape[-1]), device=device)
            i = panel[f'{name}_i'][block].reshape(-1)
            j = panel[f'{name}_j'][block].reshape(-1)
            positions = torch.as_tensor(np.stack((i, j), axis=-1), device=device)
            a, b, correct_is_b = (torch.as_tensor(panel[key][block].reshape(-1), device=device)
                                  for key in ('a', 'b', 'correct_is_b'))
            for key, value in measure(net, tokens, positions, a, b, correct_is_b, plans).items():
                pieces.setdefault(key, []).append(value.cpu().numpy())
        per_length.append({key: np.concatenate(blocks).reshape(len(ids), 4, *blocks[0].shape[1:])
                           for key, blocks in pieces.items()})
    results = {key: np.stack([length[key] for length in per_length]) for key in per_length[0]}
    return {**results, 'names': np.asarray(ARMS), 'lengths': np.asarray(LENGTHS),
            'asked': panel['asked'], 'correct_is_b': panel['correct_is_b']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemma', type=Path)
    parser.add_argument('--remap', type=Path)
    parser.add_argument('--gpt', type=Path)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--ckpt', type=Path)
    parser.add_argument('--stats', type=Path)
    parser.add_argument('--panel', type=Path)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()

    if args.out_dir is not None:
        from tokenizers import Tokenizer

        codecs = {160: PanelTokenizer(Tokenizer.from_file(str(args.gemma)), np.load(args.remap)),
                  384: PanelTokenizer(Tokenizer.from_file(str(args.gpt)))}
        panels = build_panels(codecs)
        args.out_dir.mkdir()
        stats = {}
        for size, panel in panels.items():
            with (args.out_dir / f'{size}.npz').open('xb') as stream:
                np.savez_compressed(stream, **panel)
            stats[size] = {'groups': len(panel['persons']), 'questions_per_group': 4,
                           'filler_repeats': panel['filler_repeats'].item(),
                           **{f'{name}_shape': list(panel[name].shape) for name in LENGTHS}}
        (args.out_dir / 'stats.json').write_text(json.dumps({'panels': stats, 'command': sys.argv}, indent=2) + '\n',
                                                 encoding='utf-8')
        return

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    device = 'cuda'
    net = load_net(args.ckpt, device=device)
    stats = torch.load(args.stats, map_location='cpu', weights_only=True)
    plans = {mode: move_plan(make_plan(stats, mode, 3), device) for mode in ('direct', 'matrix')}
    with np.load(args.panel) as panel:
        result = evaluate(net, panel, plans, args.batch, device)
    with args.out.open('xb') as stream:
        np.savez_compressed(stream, **result, command=np.asarray(sys.argv))


if __name__ == '__main__':
    main()
