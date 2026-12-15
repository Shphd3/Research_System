"""Frozen candidate replay and bidirectional per-head activation patching."""
import argparse
import inspect
import json
import math
import os

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from proof_cases import BASE, OUT, content
from run_frozen_panel import open_model, overlapping
from spectral_attention import FUNCTION_WORDS


CONDITIONS = ('orig', 'flip_premise', 'irrelevant_ctrl')


class Replay:
    def __init__(self, name):
        self.name = name
        self.tokenizer = Tokenizer.from_file(str(BASE[name] / 'tokenizer.json'))
        self.model, self.decoder, self.rotate = open_model(name)
        self.modules = {i: layer.self_attn for i, layer in enumerate(self.decoder.layers)
                        if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'o_proj')}
        self.gated = name == 'qwen35'
        self.heads = {i: m.o_proj.in_features // m.head_dim for i, m in self.modules.items()}
        if self.gated and os.environ.get('ROUND2_DELTA_TRIANGULAR') == '1':
            self.enable_delta_triangular()

    def enable_delta_triangular(self):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
        orig = modeling.torch_chunk_gated_delta_rule
        source = inspect.getsource(orig)
        begin = source.index('    for i in range(1, chunk_size):')
        end = source.index('    value = attn @ v_beta', begin)
        replacement = """    identity = torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    attn = torch.linalg.solve_triangular(-attn, identity.expand_as(attn),
                                         upper=False, unitriangular=True)
"""
        namespace = vars(modeling).copy()
        exec(compile(source[:begin] + replacement + source[end:], 'round2_delta_triangular', 'exec'), namespace)
        fast = namespace[orig.__name__]
        validator = torch.Generator(device='cuda').manual_seed(77)
        q, k, v = [torch.randn((2, 193, 4, 128), device='cuda', dtype=torch.bfloat16, generator=validator)
                   for _ in range(3)]
        g = -torch.rand((2, 193, 4), device='cuda', generator=validator)
        beta = torch.rand((2, 193, 4), device='cuda', generator=validator)
        params = (q, k, v, g, beta)
        before = orig(*params, use_qk_l2norm_in_kernel=True)[0].float()
        after = fast(*params, use_qk_l2norm_in_kernel=True)[0].float()
        relative = float((before-after).norm() / before.norm())
        if relative > 1e-4:
            raise ArithmeticError(f'Delta triangular equivalence check failed {relative:.4g}')
        print(f'Delta triangular equivalence, synthetic relative error {relative:.6g}', flush=True)
        for layer in self.decoder.layers:
            if hasattr(layer, 'linear_attn'):
                layer.linear_attn.chunk_gated_delta_rule = fast

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prepare(self, case):
        enc = [[self.encode(case[condition] + option) for option in case['options']]
               for condition in CONDITIONS]
        score = [[overlapping(item.offsets, len(case[condition]), len(case[condition] + option))
                  for item, option in zip(group, case['options'])]
                 for condition, group in zip(CONDITIONS, enc)]
        if any(not pos or min(pos) == 0 for pair in score for pos in pair):
            raise ValueError('Missing nonfirst candidate position')
        aligned = all([len(x.ids) for x in group] == [len(x.ids) for x in enc[0]] for group in enc)
        aligned &= all(group == score[0] for group in score)
        div = next(i for i, (a, b) in enumerate(zip(enc[0][0].ids, enc[0][1].ids)) if a != b)
        if div <= 1:
            raise ValueError('Invalid decision query')
        max_len = max(len(item.ids) for group in enc for item in group)
        ids = torch.tensor([[item.ids + [0] * (max_len - len(item.ids)) for item in group]
                            for group in enc], device='cuda')
        return ids, score, enc, div, aligned

    def evaluate(self, ids, positions, indices, div, gold):
        outputs = self.decoder(input_ids=ids, use_cache=False).last_hidden_state
        local = indices.tolist()
        queries = sorted({(j, t - 1) for j, example in enumerate(local) for t in positions[example]})
        r, p = torch.tensor(queries, device='cuda').T
        selected = outputs[r, p]
        logits = torch.cat([self.model.lm_head(group).float() for group in selected.split(192)])
        chosen = logits.log_softmax(-1).gather(1, ids[r, p + 1, None]).squeeze(-1)
        sums = torch.zeros(ids.shape[0], device='cuda').scatter_add_(0, r, chosen)
        if div is None:
            return (sums.reshape(-1, 2)[:, gold] - sums.reshape(-1, 2)[:, 1-gold]).tolist()
        token = []
        for j, example in enumerate(local):
            kk = queries.index((j, div - 1))
            token.append(float(chosen[kk].exp()))
        return sums.tolist(), token

    def baseline(self, case, with_capture):
        ids, positions, enc, div, aligned = self.prepare(case)
        positions_flat = [row for pair in positions for row in pair]
        capture = {}
        inputs = {}
        rotary = {}
        hooks = []
        if with_capture and aligned:
            for layer, module in self.modules.items():
                def capture_output(mod, args, layer=layer):
                    capture[layer] = args[0].detach()
                def capture_input(mod, args, kw, layer=layer):
                    inputs[layer] = kw['hidden_states'].detach()
                    rotary[layer] = tuple(x.detach() for x in kw['position_embeddings'])
                hooks.append(module.o_proj.register_forward_pre_hook(capture_output))
                hooks.append(module.register_forward_pre_hook(capture_input, with_kwargs=True))
        try:
            vals, first = self.evaluate(ids.flatten(0, 1), positions_flat, torch.arange(6), div, case['gold'])
        finally:
            for hook in hooks:
                hook.remove()
        gold = case['gold']
        output = {}
        for i, condition in enumerate(CONDITIONS):
            pair = vals[i * 2:i * 2 + 2]
            delta = pair[gold] - pair[1-gold]
            output[condition] = dict(delta=delta, relative_gold=1 / (1 + math.exp(-delta)),
                                     candidate_logp=pair, decision_probs=first[i * 2:i * 2 + 2])
        base = output['orig']['delta']
        f = output['flip_premise']['delta']
        c = output['irrelevant_ctrl']['delta']
        out = dict(id=case['id'], group=case['group'], family=case['family'], model=self.name,
                   div=div, aligned=aligned, decision_tokens=[ex.tokens[div] for ex in enc[0]],
                   decision_token_ids=[ex.ids[div] for ex in enc[0]], conditions=output,
                   sensitivity=abs(base-f)-abs(base-c))
        return out, (ids, positions, enc, div, capture, inputs, rotary)

    def scan(self, case, state, layer_heads=None, batch=32):
        ids, positions, _, div, capture, *_ = state
        if not capture:
            return []
        # The two receiver directions share a batch. The donor is swapped from
        # the other condition at all equal-index positions after the first token.
        jobs = layer_heads or [(l, h) for l, n in self.heads.items() for h in range(n)]
        data = []
        for offset in range(0, len(jobs), batch):
            group = jobs[offset:offset + batch]
            by_layer = {}
            for i, (layer, head) in enumerate(group):
                by_layer.setdefault(layer, []).append((i, head))
            hooks = []
            for layer, patch_list in by_layer.items():
                module = self.modules[layer]
                d = module.head_dim
                pairs = torch.tensor([[4*i+s for s in range(4)] for i, h in patch_list], device='cuda')
                dims = torch.tensor([h*d for i, h in patch_list], device='cuda')[:, None] + torch.arange(d, device='cuda')
                donors = capture[layer][[2, 3, 0, 1], 1:].permute(0, 2, 1)
                donors = donors[:, dims, :].permute(1, 0, 2, 3)
                def patch(mod, args, pairs=pairs, dims=dims, donors=donors):
                    spliced = args[0].clone()
                    spliced.transpose(1, 2)[pairs[:, :, None], dims[:, None, :], 1:] = donors
                    return (spliced,)
                hooks.append(module.o_proj.register_forward_pre_hook(patch))
            try:
                effect = self.evaluate(ids[:2].flatten(0, 1).repeat(len(group), 1),
                                       [p for pair in positions[:2] for p in pair],
                                       torch.arange(4).repeat(len(group)), None, case['gold'])
            finally:
                for hook in hooks:
                    hook.remove()
            for i, (layer, head) in enumerate(group):
                data.append(dict(layer=layer, head=head, orig_donor_flip=effect[2*i], flip_donor_orig=effect[2*i+1]))
        return data

    def attention(self, case, state, coords=None):
        _, _, enc, div, capture, inputs, rotary = state
        if not capture:
            return []
        keys = case['premise']['tokens'][self.name]
        controls = case['irrelevant']['tokens'][self.name]
        tokens = enc[0][0].tokens
        query = div - 1
        functions = [i for i in range(max(1, query - 48), query + 1)
                     if tokens[i].strip('Ġ▁').casefold() in FUNCTION_WORDS
                     and not keys[0] <= i < keys[1] and not controls[0] <= i < controls[1]]
        result = []
        for i, mod in self.modules.items():
            heads = range(self.heads[i]) if coords is None else [h for k, h in coords if k == i]
            if not list(heads):
                continue
            x = inputs[i][:1]
            d = mod.head_dim
            q = mod.q_proj(x).reshape(1, x.shape[1], -1, d * (1 + self.gated))[..., :d]
            k = mod.k_proj(x).reshape(1, x.shape[1], -1, d)
            rope = tuple(p[:1] for p in rotary[i])
            q, k = self.rotate(mod.q_norm(q).transpose(1, 2), mod.k_norm(k).transpose(1, 2), *rope)
            logits = (q[0, :, query:query+1].float() @ k[0, :, :query+1].repeat_interleave(mod.num_key_value_groups, 0)
                      .float().transpose(1, 2)).squeeze(1) * mod.scaling
            probabilities = logits[:, 1:].softmax(-1)
            probabilities = F.pad(probabilities, (1, 0))
            for h in heads:
                p = probabilities[h]
                top = p.topk(min(5, query)).indices.tolist()
                result.append(dict(layer=i, head=h, premise=float(p[slice(*keys)].mean()),
                                   irrelevant=float(p[slice(*controls)].mean()),
                                   function=float(p[functions].mean()) if functions else None,
                                   top=[(j, tokens[j], float(p[j])) for j in top]))
        return result


def append(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    handle.flush()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=BASE)
    parser.add_argument('--mode', choices=('base', 'scan'), default='base')
    parser.add_argument('--source', default='proofwriter_counterfactuals.jsonl')
    parser.add_argument('--label', default='proofwriter')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    replay = Replay(args.model)
    rows = content(OUT / args.source)
    dest = OUT / f'{args.label}_{args.model}_{args.mode}.jsonl'
    finished = {item['id'] for item in content(dest)} if dest.exists() else set()
    with dest.open('a') as handle:
        for i, case in enumerate(rows):
            if case['id'] in finished:
                continue
            row, state = replay.baseline(case, args.mode == 'scan')
            if args.mode == 'scan':
                row['heads'] = replay.scan(case, state, batch=args.batch)
                row['attention'] = replay.attention(case, state)
            append(handle, row)
            print(args.mode, args.model, i+1, len(rows), case['id'], row['aligned'], round(row['sensitivity'], 3), flush=True)
            if args.limit:
                args.limit -= 1
                if args.limit == 0:
                    break


if __name__ == '__main__':
    main()
