"""Replay paired context switches with four labelled evidence positions."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
import torch

from analyze import BASE, SEED, bootstrap_rows, write_rows
from native import NativeForward, expand_groups, load_model, with_rope


TEMPLATES = (
    ('In the {region} archive, the access code for the {item} is {code}.',
     'Question: In the {region} archive, what is the access code for the {item}?\nAnswer: The access code is'),
    ('The {region} office records the {item} with code {code}.',
     'Find the code for the {item} at the {region} office.\nThe code is'),
    ('At the {region} depot, the password for the {item} is {code}.',
     'At the {region} depot, what is the password for the {item}?\nThe password is'),
    ('The {item} in the {region} wing uses the code {code}.',
     'What code does the {item} in the {region} wing use?\nIt is'),
    ('The technician in the {region} lab lists {code} as the code for the {item}.',
     'A request comes from the {region} lab. What code is listed for the {item}?\nThe code is'),
    ('For the {item}, the {region} branch uses {code} as the password.',
     'Please give the password for the {item} used by the {region} branch.\nThe password is'),
    ('The {region} shelter labels the {item} with the word {code}.',
     'A visitor asks about the {item} from the {region} shelter. What word is on its label?\nIt is'),
    ('According to the {region} crew, the {item} has access code {code}.',
     'Refer to the {region} crew. Which access code belongs to the {item}?\nThe code is'),
)
LEXICONS = {
    'fit': (('north', 'south', 'east', 'west', 'upper', 'lower'),
            ('lantern', 'engine', 'radio', 'switch', 'basket', 'camera'),
            ('amber', 'olive', 'scarlet', 'blue', 'violet', 'orange', 'purple', 'white')),
    'test': (('central', 'coastal', 'main', 'remote', 'front', 'rear'),
             ('mirror', 'cable', 'jacket', 'helmet', 'hammer', 'bottle'),
             ('silver', 'green', 'gold', 'yellow', 'black', 'red', 'pink', 'brown')),
}


def encode(tokenizer, prefix, fact_spans, code_spans, code_ids):
    enc = tokenizer.encode(prefix, add_special_tokens=False)
    offsets = enc.offsets
    facts = [[i for i, (a, b) in enumerate(offsets) if a < stop and start < b]
             for start, stop in fact_spans]
    codes = [[i for i, (a, b) in enumerate(offsets) if a < stop and start < b]
             for start, stop in code_spans]
    if any(len(indices) != 1 or enc.ids[indices[0]] != token for indices, token in zip(codes, code_ids)):
        return None
    code_positions = [x[0] for x in codes]
    assert all(i in f for i, f in zip(code_positions, facts))
    assert max(code_positions) < len(enc.ids) - 1
    return enc.ids, facts, code_positions


def generate_pairs(tokenizer, split, num_pairs, rng):
    lexicon = LEXICONS[split]
    codebook = {code: tokenizer.encode(' ' + code, add_special_tokens=False).ids for code in lexicon[2]}
    codebook = {code: tokens[0] for code, tokens in codebook.items() if len(tokens) == 1}
    result = []
    for pair in range(num_pairs):
        template_id = (0 if split == 'fit' else 4) + pair % 4
        statement, question = TEMPLATES[template_id]
        for attempt in range(80):
            regions = rng.choice(lexicon[0], 2, replace=False).tolist()
            items = rng.choice(lexicon[1], 2, replace=False).tolist()
            tested_item = int(rng.integers(2))
            codes = rng.choice(list(codebook), 4, replace=False).tolist()
            code_ids = [codebook[code] for code in codes]
            prefix = 'The following is a list of records.\n\n'
            order = rng.permutation(4).tolist()
            region_of = [r // 2 for r in order]
            fact_spans, code_spans = [], []
            for slot, (record, code) in enumerate(zip(order, codes)):
                sentence = statement.format(region=regions[record // 2], item=items[record % 2], code=code)
                i = sentence.index(code, sentence.index(' ' + code))
                fact_spans.append((len(prefix), len(prefix) + len(sentence)))
                code_spans.append((len(prefix) + i, len(prefix) + i + len(code)))
                prefix += sentence + ('\n' if slot < 3 else '\n\n')
            variants = []
            for region in range(2):
                text = prefix + question.format(region=regions[region], item=items[tested_item])
                encoded = encode(tokenizer, text, fact_spans, code_spans, code_ids)
                if encoded is None:
                    break
                ids, facts, positions = encoded
                variants.append(dict(split=split, pair=pair, template=template_id, text=text,
                                     ids=ids, facts=facts, positions=positions, codes=codes,
                                     candidate_ids=code_ids, regions=regions, region_of=region_of,
                                     gold_region=region, gold=order.index(2 * region + tested_item)))
            if len(variants) != 2 or len(variants[0]['ids']) != len(variants[1]['ids']):
                continue
            # The target answer flips after changing exactly one input token.
            changed = np.flatnonzero(np.array(variants[0]['ids']) != np.array(variants[1]['ids']))
            if len(changed) != 1 or changed[0] <= max(variants[0]['positions']):
                continue
            assert variants[0]['positions'] == variants[1]['positions']
            assert variants[0]['ids'][-1] == variants[1]['ids'][-1]
            for row in variants:
                row['changed_position'] = int(changed[0])
            result.extend(variants)
            break
        else:
            raise ValueError(f'No eligible context pair for {split} template {template_id}')
    return result


def group_weights(rows, length, semantic):
    weights = np.zeros((len(rows), 2, length), dtype=np.float32)
    for i, row in enumerate(rows):
        for j, span in enumerate(row['facts']):
            g = row['region_of'][j] if semantic else j // 2
            weights[i, g, span] = 1
    assert (weights.sum(-1) > 0).all()
    return torch.as_tensor(weights / weights.sum(-1, keepdims=True), device='cuda')


def pooled_key_scores(q, pre, weights, rope, representative, scale):
    # Rotate both group summaries at the same reference position, so the
    # summary of a later region has no built-in position advantage.
    group_key = torch.einsum('bgt,bhtd->bhgd', weights, pre.float())
    cos, sin = (x.expand(len(pre), -1, -1)[torch.arange(len(pre), device=pre.device), representative][:, None]
                for x in rope)
    group_key = with_rope(group_key, cos, sin)
    return torch.einsum('bhd,bhgd->bhg', q, expand_groups(group_key, q.shape[1])) * scale


def token_scores(q, k, index, scale):
    anchors = k[torch.arange(len(k), device=k.device)[:, None], :, index].transpose(1, 2)
    return torch.einsum('bhd,bhnd->bhn', q, expand_groups(anchors.float(), q.shape[1])) * scale


@torch.inference_mode()
def collect(rows, model, implementation, batch_size):
    tensors = {key: [] for key in ('semantic', 'fixed', 'native', 'direct_l3', 'direct_l13',
                                   'answer_logits', 'unrestricted')}
    scale = model.config.head_dim ** -.5
    with NativeForward(model, implementation) as reader:
        for start in range(0, len(rows), batch_size):
            docs = rows[start:start + batch_size]
            length = max(len(x['ids']) for x in docs)
            ids = torch.as_tensor([x['ids'] + [model.config.eos_token_id] * (length - len(x['ids']))
                                   for x in docs], device='cuda')
            last = torch.tensor([len(x['ids']) - 1 for x in docs], device='cuda')
            row_index = torch.arange(len(docs), device='cuda')
            query_index = torch.tensor([x['positions'] for x in docs], device='cuda')
            anchors = (query_index[:, 0] + query_index[:, -1]) // 2
            semantic = group_weights(docs, length, True)
            fixed = group_weights(docs, length, False)
            final = reader.forward(ids)
            full_logits = model.lm_head(final[row_index, last]).float()
            options = torch.as_tensor([x['candidate_ids'] for x in docs], device='cuda')
            tensors['answer_logits'].append(full_logits.gather(1, options).cpu().numpy())
            tensors['unrestricted'].append(full_logits.argmax(-1).cpu().numpy())
            layer_scores = {key: [] for key in ('semantic', 'fixed', 'native', 'direct_l3', 'direct_l13')}
            for layer, (q, k, _) in reader.qkv.items():
                q = q[row_index, :, last].float()
                ks = reader.pre_keys[layer]
                layer_scores['semantic'].append(pooled_key_scores(q, ks, semantic, reader.rope, anchors, scale))
                layer_scores['fixed'].append(pooled_key_scores(q, ks, fixed, reader.rope, anchors, scale))
                layer_scores['native'].append(token_scores(q, k, query_index, scale))
                layer_scores['direct_l3'].append(token_scores(q, reader.qkv[3][1], query_index, scale))
                layer_scores['direct_l13'].append(token_scores(q, reader.qkv[13][1], query_index, scale))
            for key, chunks in layer_scores.items():
                tensors[key].append(torch.stack(chunks, dim=1).cpu().numpy())
    return {key: np.concatenate(blocks) for key, blocks in tensors.items()}


def metadata(rows):
    return tuple(np.asarray([x[k] for x in rows]) for k in ('gold', 'gold_region', 'region_of', 'positions'))


def best_head(correct, lower=0, upper=28):
    scores = correct.mean(0)[lower:upper]
    l, h = np.unravel_index(scores.argmax(), scores.shape)
    return int(l + lower), int(h)


def choose_in(scores, allowed):
    return np.where(allowed, scores, -np.inf).argmax(-1)


def run(args):
    start = time.monotonic()
    rng = np.random.default_rng(SEED + 1)
    tokenizer = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
    fits = generate_pairs(tokenizer, 'fit', args.fit, rng)
    tests = generate_pairs(tokenizer, 'test', args.test, rng)
    with (args.output / 'paired_prompts.jsonl').open('w') as f:
        for row in fits + tests:
            f.write(json.dumps(row) + '\n')
    model, implementation = load_model(args.model)
    dev = collect(fits, model, implementation, args.batch)
    print(f'Collected {len(fits)} discovery queries', flush=True)
    target, region, memberships, _ = metadata(fits)
    group_head = best_head(dev['semantic'].argmax(-1) == region[:, None, None], 14)
    fixed_head = best_head(dev['fixed'].argmax(-1) == target[:, None, None] // 2, 14)
    fine_head = best_head(choose_in(dev['native'], memberships[:, None, None] == region[:, None, None, None])
                          == target[:, None, None], 0, 14)
    flat_head = best_head(dev['native'].argmax(-1) == target[:, None, None])
    deep_head = best_head(dev['native'].argmax(-1) == target[:, None, None], 14)
    del dev
    test = collect(tests, model, implementation, args.batch)
    target, region, memberships, positions = metadata(tests)
    coarse_prediction = test['semantic'][:, group_head[0], group_head[1]].argmax(-1)
    fixed_prediction = test['fixed'][:, group_head[0], group_head[1]].argmax(-1)
    fixed_best = test['fixed'][:, fixed_head[0], fixed_head[1]].argmax(-1)
    fine_scores = test['native'][:, fine_head[0], fine_head[1]]
    true_group = memberships == region[:, None]
    semantic_group = memberships == coarse_prediction[:, None]
    flipped_mapping = ~semantic_group
    position_group = np.arange(4) // 2
    chosen = {
        'semantic_then_native_fine': choose_in(fine_scores, semantic_group),
        'fixed_then_native_fine': choose_in(fine_scores, position_group == fixed_prediction[:, None]),
        'best_fixed_then_native_fine': choose_in(fine_scores, position_group == fixed_best[:, None]),
        'swapped_mapping_then_native_fine': choose_in(fine_scores, flipped_mapping),
        'nearest_two_then_native_fine': choose_in(fine_scores, position_group == 1),
        'gold_region_then_native_fine': choose_in(fine_scores, true_group),
        'native_fine_flat': fine_scores.argmax(-1),
        'native_best_flat': test['native'][:, flat_head[0], flat_head[1]].argmax(-1),
        'deep_native_flat': test['native'][:, deep_head[0], deep_head[1]].argmax(-1),
        'deep_Q_shallow_L3_K': test['direct_l3'][:, deep_head[0], deep_head[1]].argmax(-1),
        'deep_Q_middle_L13_K': test['direct_l13'][:, deep_head[0], deep_head[1]].argmax(-1),
        'native_model_four_way': test['answer_logits'].argmax(-1),
        'always_nearest': positions.argmax(-1),
    }
    metrics = {method: pred == target for method, pred in chosen.items()}
    metrics['semantic_region_recall'] = coarse_prediction == region
    metrics['fixed_region_recall'] = fixed_prediction == target // 2
    metrics['best_fixed_region_recall'] = fixed_best == target // 2
    metrics['nearest_two_recall'] = target >= 2
    metrics['random_mapping_then_native_fine'] = (
        metrics['semantic_then_native_fine'].astype(float) + metrics['swapped_mapping_then_native_fine']) / 2
    gold_ids = np.take_along_axis(np.asarray([x['candidate_ids'] for x in tests]), target[:, None], axis=1)[:, 0]
    metrics['native_model_open_vocab'] = test['unrestricted'] == gold_ids
    result = []
    for method, correct in metrics.items():
        assert len(correct) == 2 * args.test
        paired = correct.reshape(-1, 2)
        mean, lo, hi = bootstrap_rows(paired.mean(1), rng)
        both = paired.prod(1) if method != 'random_mapping_then_native_fine' else np.stack([
            metrics['semantic_then_native_fine'].reshape(-1, 2).prod(1),
            metrics['swapped_mapping_then_native_fine'].reshape(-1, 2).prod(1),
        ]).mean(0)
        result.append(dict(method=method, queries=len(correct), pairs=args.test, accuracy=mean, lo=lo, hi=hi,
                           both_contexts=float(both.mean())))
    write_rows(args.output / 'retrieval.csv', result)
    write_rows(args.output / 'retrieval_by_query.csv', [dict(
        pair=row['pair'], template=row['template'], query_region=row['gold_region'], target=row['gold'],
        chosen_region=int(coarse_prediction[i]), fixed_prediction=int(fixed_prediction[i]),
        **{method: int(pred[i]) for method, pred in chosen.items()},
        gold_answer_margin=float(test['answer_logits'][i, target[i]] -
                                 np.delete(test['answer_logits'][i], target[i]).max()),
    ) for i, row in enumerate(tests)])
    comparisons = []
    for candidate in ('best_fixed_then_native_fine', 'random_mapping_then_native_fine', 'native_best_flat'):
        delta = metrics['semantic_then_native_fine'].astype(float) - metrics[candidate]
        effect, lo, hi = bootstrap_rows(delta.reshape(-1, 2).mean(1), rng)
        comparisons.append(dict(baseline=candidate, delta_accuracy=effect, lo=lo, hi=hi))
    write_rows(args.output / 'paired_differences.csv', comparisons)
    np.savez_compressed(args.output / 'per_head_scores.npz', **test)
    info = dict(model=str(args.model), fit_pairs=args.fit, test_pairs=args.test, seed=SEED + 1,
                group_head=group_head, fixed_head=fixed_head, fine_head=fine_head, flat_head=flat_head,
                deep_head=deep_head, max_tokens=max(len(x['ids']) for x in tests), candidates=4,
                same_positions_and_last_token=True, intervened_query_tokens=1,
                seconds=time.monotonic() - start)
    (args.output / 'retrieval_receipt.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=BASE)
    parser.add_argument('--fit', type=int, default=160, help='Discovery pairs')
    parser.add_argument('--test', type=int, default=256, help='Held-out pairs')
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
