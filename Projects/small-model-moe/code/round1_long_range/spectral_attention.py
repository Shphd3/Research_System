"""Causal Attention replay from a frozen block input and its native positions."""

import math
import re

import torch
import torch.nn.functional as F


CUTS = (5, 10, 20)
FUNCTION_WORDS = set("a an and as at be but by for from if in is it of or that the then to was were which with".split())
PUNCT = re.compile(r"^[^\w\s]+$")


def layer_spectra(module, gated):
    weights = [getattr(module, f"{name}_proj").weight for name in ("q", "k", "v")]
    if gated:
        width = weights[0].shape[-1]
        weights[0] = weights[0].reshape(-1, 2, module.head_dim, width)[:, 0].reshape(-1, width)
    factors = []
    for weight in weights:
        left, singular, right = torch.linalg.svd(weight.double(), full_matrices=False, driver="gesvd")
        rank = math.ceil(singular.numel() * max(CUTS) / 100)
        energy = singular.square()
        factors.append((weight.float(), (left[:, :rank] * singular[:rank]).float(),
                        right[:rank].float().contiguous(),
                        {cut: float(energy[:math.ceil(singular.numel() * cut / 100)].sum() / energy.sum())
                         for cut in CUTS}))
    return factors


def split_projection(inputs, weights, percentage):
    full, left, right, _ = weights
    rank = math.ceil(min(full.shape) * percentage / 100)
    return F.linear(F.linear(inputs, right[:rank]), left[:, :rank])


def attention_replay(module, inputs, positions, queries, rotate, weights, gated):
    """Return native and branch probability rows and a logit additivity audit."""
    seq = inputs.shape[1]
    dim = module.head_dim
    query_positions = torch.as_tensor(queries, device=inputs.device)

    def heads(x):
        return x.view(1, x.shape[1], -1, dim).transpose(1, 2)

    def rope(q, k, rotary):
        return rotate(q, k, *rotary)

    q_raw = module.q_proj(inputs)
    gate = None
    if gated:
        q_raw, gate = q_raw.reshape(1, seq, -1, 2 * dim).chunk(2, dim=-1)
        q_raw = q_raw.reshape(1, seq, -1)
        gate = gate.reshape(1, seq, -1)[:, query_positions].float().sigmoid()
    k_raw = module.k_proj(inputs)
    v_raw = module.v_proj(inputs)
    q_native, k_native = rope(heads(module.q_norm(q_raw.view(1, seq, -1, dim)).flatten(2)),
                              heads(module.k_norm(k_raw.view(1, seq, -1, dim)).flatten(2)), positions)
    q_native = q_native[:, :, query_positions].float()
    k_native = k_native.float()
    groups = module.num_key_value_groups
    mask = torch.arange(seq, device=inputs.device)[None, :] > query_positions[:, None]
    def logits(q, k):
        return ((q @ k.repeat_interleave(groups, dim=1).transpose(-1, -2)) * module.scaling)[0]

    def probs(score):
        return score.masked_fill(mask, -torch.inf).softmax(-1)

    native_logits = logits(q_native, k_native)
    result = {"native": (probs(native_logits), heads(v_raw).float()[0])}
    x = inputs.float()
    q_full, k_full, v_full = [F.linear(x, w[0]) for w in weights]

    def normalized_rotation(q, k):
        q = module.q_norm(q.view(1, seq, -1, dim)).flatten(2)
        k = module.k_norm(k.view(1, seq, -1, dim)).flatten(2)
        a, b = rope(heads(q), heads(k), positions)
        return a[:, :, query_positions], b

    # Shared native denominators make the four signed logit terms additive.
    def frozen_norm(w, source, norm):
        source = source.view(1, seq, -1, dim)
        gains = norm.weight.float() + int(gated)
        eps = norm.eps if gated else norm.variance_epsilon
        return (w.view_as(source) * torch.rsqrt(source.square().mean(-1, keepdim=True) + eps)
                * gains).flatten(2)

    def rotate_linear(q, k):
        a, b = rope(heads(q), heads(k), positions)
        return a[:, :, query_positions], b

    fp_q, fp_k = normalized_rotation(q_full, k_full)
    fp_logits = logits(fp_q, fp_k)
    audits = {}
    for cut in CUTS:
        q_top, k_top, v_top = [split_projection(x, w, cut) for w in weights]
        q_rem, k_rem, v_rem = q_full - q_top, k_full - k_top, v_full - v_top
        for name, q, k, v in (("top", q_top, k_top, v_top), ("rest", q_rem, k_rem, v_rem)):
            q, k = normalized_rotation(q, k)
            result[f"{name}{cut}"] = (probs(logits(q, k)), heads(v).float()[0])

        qtop, ktop = rotate_linear(frozen_norm(q_top, q_full, module.q_norm),
                                  frozen_norm(k_top, k_full, module.k_norm))
        qrest, krest = rotate_linear(frozen_norm(q_rem, q_full, module.q_norm),
                                    frozen_norm(k_rem, k_full, module.k_norm))
        pure = logits(qtop, ktop) + logits(qrest, krest)
        mixed = logits(qtop, krest) + logits(qrest, ktop)
        audits[cut] = {"additivity_max_abs": float((pure + mixed - fp_logits).abs().max()),
                       "native_fp32_max_abs": float((fp_logits - native_logits).abs().max()),
                       "mixed_rms": float(mixed.square().mean().sqrt())}
    return result, audits, gate


def dependency_targets(document, starts, ends, query_positions):
    """Match explicit dependencies to causal non-ancestors from the same text."""
    local = {step["id"]: i for i, step in enumerate(document["steps"])}
    edges = {(local[edge["source"]], local[edge["target"]]) for edge in document["edges"]}
    ancestors = {i: set() for i in range(len(starts))}
    for i, j in sorted(edges, key=lambda pair: starts[pair[1]]):
        ancestors[j].update({i} | ancestors[i])
    targets = []
    for i, j in sorted(edges):
        q = query_positions[j]
        if q < ends[i] - 1:
            continue
        width = min(int(ends[i] - starts[i]), 16)
        distance = int(q - (ends[i] - 1))
        candidates = []
        for k, k_start in enumerate(starts):
            for l, l_end in enumerate(ends):
                nq = query_positions[l]
                if k == i or k == l or k in ancestors[l] or l_end <= starts[l] or nq < ends[k] - 1:
                    continue
                if ends[k] - k_start < width:
                    continue
                diff = int(abs((nq - ends[k] + 1) - distance))
                if diff <= max(8, 0.2 * distance):
                    candidates.append((diff, l != j, abs((ends[k] - k_start) - width), k, l))
        choice = min(candidates) if candidates else None
        targets.append((i, j, width, distance, choice))
    return targets


def span_statistics(document, starts, ends, tokens, layer, module, probabilities,
                    gate, targets, queries, query_positions, model, case_step_ids):
    by_query = {position: row for row, position in enumerate(queries)}
    layer_rows, cases = [], []
    o = module.o_proj.weight.float().view(module.o_proj.out_features, -1, module.head_dim)
    for i, j, width, distance, match in targets:
        q = query_positions[j]
        idx = by_query[q]
        source_keys = list(range(int(ends[i]) - width, int(ends[i])))
        first = max(0, q - 31)
        function = [k for k in range(q, first - 1, -1)
                    if tokens[k].strip().lower() in FUNCTION_WORDS and k not in source_keys][:width]
        punctuation = [k for k in range(q, first - 1, -1) if PUNCT.fullmatch(tokens[k].strip())][:width]
        for label, (prob, value) in probabilities.items():
            head_prob = prob[:, idx]
            true_mass = head_prob[:, source_keys].sum(-1)
            full_span_mass = head_prob[:, int(starts[i]):int(ends[i])].sum(-1)
            match_mass = torch.full_like(true_mass, torch.nan)
            if match:
                _, _, _, k, l = match
                control_ix = by_query[query_positions[l]]
                match_mass = prob[:, control_ix, int(ends[k]) - width:int(ends[k])].sum(-1)
            def token_means(keys):
                return head_prob[:, keys].mean(-1) if keys else torch.full_like(true_mass, torch.nan)

            # Keep QK and V effects separately measurable. Native-source value write blocks.
            per_head_value = value.repeat_interleave(module.num_key_value_groups, dim=0)
            edge_v = (head_prob[:, source_keys, None] * per_head_value[:, source_keys]).sum(1)
            if gate is not None:
                edge_v *= gate[0, idx].view(-1, module.head_dim)
            write_norm = torch.einsum("ohd,hd->ho", o, edge_v).norm(dim=-1)
            native_p = probabilities["native"][0][:, idx, source_keys]
            ov_only = (native_p[..., None] * per_head_value[:, source_keys]).sum(1)
            if gate is not None:
                ov_only *= gate[0, idx].view(-1, module.head_dim)
            ov_norm = torch.einsum("ohd,hd->ho", o, ov_only).norm(dim=-1)
            cols = torch.stack((true_mass, full_span_mass, match_mass, token_means(function),
                                token_means(punctuation), head_prob[:, 0], write_norm, ov_norm), dim=1).cpu().tolist()
            for head, (true, full, ctrl, func, punct, first_mass, write, ov_write) in enumerate(cols):
                layer_rows.append({
                    "doc_id": document["id"], "family": document["family"], "split": document["split"],
                    "dataset": document["dataset"], "model": model, "layer": layer, "head": head,
                    "source_id": document["steps"][i]["id"], "step_id": document["steps"][j]["id"],
                    "query_index": q, "distance": distance, "key_count": width,
                    "query_kind": "step_onset" if q == starts[j] - 1 else "verified_prefix",
                    "nonedge_source_id": document["steps"][match[3]]["id"] if match else "",
                    "nonedge_step_id": document["steps"][match[4]]["id"] if match else "",
                    "distance_error": match[0] if match else "", "same_query": int(not match[1]) if match else "",
                    "branch": label, "edge_mass": true, "edge_mass_full_span": full,
                    "control_mass": ctrl, "function_token_mean": func,
                    "punct_token_mean": punct, "first_token_mass": first_mass, "write_norm": write,
                    "ov_only_write_norm": ov_write,
                })
            if (label in ("native", "top10", "rest10") and
                    document["steps"][j]["id"] in case_step_ids and layer in (11, 13, 15)):
                vals, inds = head_prob.topk(min(5, head_prob.shape[-1]), dim=-1)
                cases.append({
                    "doc_id": document["id"], "step_id": document["steps"][j]["id"],
                    "source_id": document["steps"][i]["id"], "layer": layer, "branch": label,
                    "query_index": q, "query_token": tokens[q], "distance": distance,
                    "query_kind": "step_onset" if q == starts[j] - 1 else "verified_prefix",
                    "source_true": document["steps"][i]["text"], "step_text": document["steps"][j]["text"],
                    "source_key_start": source_keys[0], "source_key_end": source_keys[-1] + 1,
                    "heads": [[{"index": k, "token": tokens[k], "mass": weight}
                               for weight, k in zip(hv, hi)] for hv, hi in zip(vals.cpu().tolist(), inds.cpu().tolist())],
                })
    return layer_rows, cases
