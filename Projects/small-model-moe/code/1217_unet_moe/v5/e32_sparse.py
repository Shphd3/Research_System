"""Sparse expert execution for native and primary-conditioned E1 routing."""
from functools import partial
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

from e1_model import (ACTIVE_FIXED_GATES, ACTIVE_GATES, ACTIVE_INPUT_GATES, ALL_READ_GATES, ALL_RECALL_GATES,
                      CHOICE_GATES, CONTEXT_FFN_GATES, CONTEXT_READ_GATES,
                      GATE_SIGNAL_EPS, HISTORY_FFN_GATES, MASS_GATES, PART_GATES, PRIMARY_EXPERT_GATES, RECALL_FFN_GATES,
                      SELECTED_ONLY_FFN_GATES, SUPPLY_GATES, VECTOR_GATES,
                      _apply_rotary, _disable_autocast, heads, merge_heads, primary_expert,
                      prior_gate_features, route_from_primary, seen_in_prefix, top_with_primary)
from e1_model import COMPLEMENT_GATES, EVIDENCE_FFN_GATES, FEATURE_GATES, KEY_STEER_GATES, PRECISION_GATES, SCORE_GATES, SOFT_MATCH_GATES
from e40_recall import recall_ffn_scores, recall_left_cue, recall_positions, recall_read
from e50_feature import feature_scores, selected_feature_inputs
import e51_write
from e52_complement import complement_delta, complement_routing
from e53_match import soft_match, soft_read
from e54_precision import precision_match
from e60_keys import steer_query
from e64_score import score_attention


from e65_evidence import evidence_direction, evidence_mixture, evidence_scores, evidence_weights
import e66_velocity
from e1_model import DEMAND_GATES
from e67_demand import demand_read


class HistoryCache(NamedTuple):
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    tokens: torch.Tensor


class ContextCache(NamedTuple):
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    ffn: tuple[tuple[torch.Tensor, torch.Tensor], ...]


def delayed_ffn_input(value, past, delay):
    length = value.shape[1]
    joined = value if past is None else torch.cat((past, value), dim=1)
    missing = length + delay - joined.shape[1]
    padded = F.pad(joined, (0, 0, missing, 0)) if missing else joined
    return padded[:, -length - delay:-delay], joined[:, -delay:]


def history_ffn_mask(tokens, rule):
    if rule == 'hist_all':
        return torch.ones_like(tokens, dtype=torch.bool)
    seen = seen_in_prefix(tokens)
    if rule == 'hist_lag':
        return torch.cat((torch.zeros_like(seen[:, :1]), seen[:, :-1]), dim=-1)
    return seen


def dispatch(layer, x, routes, *, per_slot=False, write=None, active=None):
    """Group expert assignments and optionally score partners in the primary pass."""
    if active is not None:
        assert not per_slot and write is None and routes.shape[-1] == 1
        gate, rule = active
        gate_weight = gate.weight.view(layer.experts, layer.experts, gate.in_features)
        gate_bias = gate.bias.view(layer.experts, layer.experts)
        shifts = []
    experts = routes.flatten()
    order = experts.argsort(stable=True)
    counts = experts.bincount(minlength=layer.experts).tolist()
    if per_slot:
        grouped = x.flatten(0, 2).index_select(0, order)
    else:
        rows = order // routes.shape[-1]
        grouped = x.flatten(0, 1).index_select(0, rows)
    outputs = []
    start = 0
    if write is not None:
        write.order = order
    for expert, group in enumerate(grouped.split(counts)):
        if counts[expert]:
            hidden = F.gelu(group @ layer.expert_w1[expert])
            weight = layer.expert_w2[expert]
            if write is None:
                output = hidden @ weight
                outputs.append(output)
            else:
                outputs.append(write.project(hidden, weight, start))
                start += counts[expert]
            if active is not None:
                with _disable_autocast(x.device):
                    if rule == 'act_bias':
                        u = torch.zeros_like(hidden, dtype=torch.float32)
                    else:
                        signal = group if rule in ACTIVE_INPUT_GATES else output if rule == 'act_output' else hidden
                        u = prior_gate_features(signal)
                    shifts.append(.5 * F.linear(u, gate_weight[expert].float(), gate_bias[expert].float()).tanh())
    restore = order.argsort()
    values = torch.cat(outputs, dim=0).index_select(0, restore).reshape(*routes.shape, layer.dim)
    if active is not None:
        shift = torch.cat(shifts, dim=0).index_select(0, restore).reshape(*x.shape[:-1], layer.experts)
        return values, counts, shift
    return values, counts


def partner_of(top, primary):
    return top.gather(-1, top[..., :1].eq(primary).long())


def vector_mix_weights(selected_scores, routes, x, values, gate, rule):
    """Compute FP32 mixture weights for the two already dispatched slots."""
    selected_scores = selected_scores.float()
    weight = gate.weight[routes].float()
    bias = gate.bias[routes].float()
    if rule == 'ffmix_input':
        signal = prior_gate_features(x).unsqueeze(-2)
        weighted = weight * signal
    elif rule == 'ffmix_bias':
        weighted = weight
    else:
        weighted = weight * prior_gate_features(values)
    if rule == 'ffmix_scalar':
        shift = .5 * (weighted.sum(-1) / math.sqrt(values.shape[-1]) + bias).tanh()
        weights = (selected_scores + shift).softmax(dim=-1)
        return weights.unsqueeze(-1).expand_as(values)
    shift = .5 * (weighted + bias.unsqueeze(-1)).tanh()
    logits = selected_scores.unsqueeze(-1) + shift
    # Lay out each channel's two logits like the native two-slot softmax.
    return logits.transpose(-1, -2).contiguous().softmax(dim=-1).transpose(-1, -2)


def supply_expert_inputs(x, residual, read, routes, weights, gate, rule):
    """Supply each native slot with an FP32 offset before the expert projections."""
    with _disable_autocast(x.device):
        if rule == 'supply_static':
            features = torch.ones_like(residual, dtype=torch.float32)
        else:
            features = prior_gate_features(read if rule == 'supply_self' else residual)
        scores = .5 * F.linear(features, gate.weight.float(), gate.bias.float()).tanh()
        shift = scores.gather(-1, routes)
        mean = (weights.detach() * shift).sum(dim=-1, keepdim=True)
        offsets = mean.expand_as(shift) if rule == 'supply_shared' else shift - mean
        direction = (x if rule == 'supply_mix' else read).float()
        direction = direction * (direction.square().mean(-1, keepdim=True) + GATE_SIGNAL_EPS).rsqrt()
        inputs = x.float().unsqueeze(-2) + offsets.unsqueeze(-1) * direction.unsqueeze(-2)
    return inputs.to(x.dtype)


def choice_scores(x, residual, read, gate, rule):
    if rule == 'choose_cross':
        cross = prior_gate_features(residual) * prior_gate_features(read)
        features = prior_gate_features(cross)
    elif rule == 'choose_input':
        features = prior_gate_features(x)
    else:
        features = torch.ones_like(x, dtype=torch.float32)
    scores = .5 * F.linear(features, gate.weight.float(), gate.bias.float()).tanh()
    return scores * 0. if rule == 'choose_noise' else scores


def choose_partner(native, routes, weights, x, residual, read, gate, rule):
    """Choose one partner before dispatch and attach the local training gradient."""
    router = native.detach().float()
    primary, partner = routes.split(1, dim=-1)
    alternative = router.scatter(-1, routes, -torch.inf).argmax(dim=-1, keepdim=True)
    gap = router.gather(-1, partner) - router.gather(-1, alternative)
    partner_weight = weights[..., 1:].detach()
    eligible = (partner_weight >= .1) & (gap <= .5)
    scores = choice_scores(x, residual, read, gate, rule)
    diff = -gap + scores.gather(-1, alternative) - scores.gather(-1, partner)
    if gate.training:
        logit = diff / .30
        draw = torch.rand(logit.shape, dtype=logit.dtype, device=logit.device)
        swap = eligible & (draw < logit.sigmoid())
        logq = F.logsigmoid(torch.where(swap, logit, -logit))
        correction = eligible.float() * partner_weight * (logq - logq.detach())
        weights = weights + torch.cat((-correction, correction), dim=-1)
    else:
        swap = eligible & (diff > 0.)
    routes = torch.cat((primary, torch.where(swap, alternative, partner)), dim=-1)
    return routes, weights


def history_ffn_shift(x, gate, rule, history):
    features = (torch.zeros_like(x, dtype=torch.float32) if rule == 'hist_static'
                else prior_gate_features(x))
    shift = .5 * F.linear(features, gate.weight.float(), gate.bias.float()).tanh()
    return shift.masked_fill(~history.unsqueeze(-1), 0.)


def history_ffn_scores(native, x, gate, rule, history):
    return native + history_ffn_shift(x, gate, rule, history)


def sparse_ffn(layer, x, gate, rule, *, residual=None, read=None, history=None,
               past_ffn=(None, None), next_ffn=None, recall=None, write_spec=None, evidence=None, split=None):
    if rule in PART_GATES:
        from e39_parts import part_ffn

        return part_ffn(layer, x, gate, rule)
    history_gate = rule in HISTORY_FFN_GATES
    mass_gate = rule in MASS_GATES
    context_gate = rule in CONTEXT_FFN_GATES
    recall_gate = rule in RECALL_FFN_GATES
    feature_gate = rule in FEATURE_GATES
    complement_gate = rule in COMPLEMENT_GATES
    active_gate = rule in ACTIVE_GATES
    evidence_gate = rule in EVIDENCE_FFN_GATES
    if active_gate:
        assert write_spec is None
    write = e51_write.LayerWrite(*write_spec) if write_spec is not None and layer.expert_w2.requires_grad else None
    write_options = {'write': write} if write is not None else {}
    dtype = torch.float64 if x.dtype == torch.float64 and not complement_gate else torch.float32
    with _disable_autocast(x.device):
        router = layer.router.weight.to(dtype)
        native = F.linear(x.to(dtype), router)
        scores = history_ffn_scores(native, x, gate, rule, history) if history_gate else native
        if context_gate:
            delay = 2 if rule == 'ctx_lag' else 1
            prior_x, recent_x = delayed_ffn_input(x, past_ffn[0], delay)
            prior_scores, recent_scores = delayed_ffn_input(native, past_ffn[1], delay)
            if next_ffn is not None:
                next_ffn.append((recent_x.clone(), recent_scores.clone()))
            alpha = .5 * F.linear(prior_gate_features(x), gate.weight.float(), gate.bias.float()).tanh()
            if rule == 'ctx_share':
                alpha = alpha.mean(-1, keepdim=True).expand_as(alpha)
            if rule != 'ctx_input':
                scores = native + alpha * prior_scores
        elif recall_gate:
            prior_x, valid = recall
            scores, alpha = recall_ffn_scores(native, x, router, gate, rule, prior_x, valid)
        elif feature_gate:
            scores, feature = feature_scores(native, router, residual, read, gate, rule)
        if split is not None:
            scores = split(x, native)
        selection_scores = native if rule in ('hist_weight', 'ctx_weight', 'rec_weight', 'feat_fixed') else scores
        if mass_gate:
            shift = history_ffn_shift(x, gate, rule, history)
            if rule in ('mass_pair', 'mass_all'):
                selection_scores = native + shift
        selected_top, primary = primary_expert(selection_scores)
        if evidence_gate:
            direction, mass = evidence
            scores = evidence_scores(native, x, gate, direction, mass, rule)
            if rule != 'ev_fixed':
                selected_top = top_with_primary(scores, primary)
    vector_gate = rule in VECTOR_GATES
    supply_gate = rule in SUPPLY_GATES
    choice_gate = rule in CHOICE_GATES
    if (gate is None or vector_gate or supply_gate or choice_gate or history_gate or context_gate
            or recall_gate or mass_gate or feature_gate or evidence_gate):
        routes = torch.cat((primary, partner_of(selected_top, primary)), dim=-1)
        if supply_gate or choice_gate:
            with _disable_autocast(x.device):
                weights = scores.gather(-1, routes).softmax(dim=-1)
                if choice_gate:
                    routes, weights = choose_partner(native, routes, weights, x, residual, read, gate, rule)
        if supply_gate:
            inputs = supply_expert_inputs(x, residual, read, routes, weights, gate, rule)
            values, counts = dispatch(layer, inputs, routes, per_slot=True)
        elif feature_gate and rule != 'feat_select':
            with _disable_autocast(x.device):
                inputs = selected_feature_inputs(x, routes, feature)
            values, counts = dispatch(layer, inputs, routes, per_slot=True, **write_options)
        elif context_gate or recall_gate:
            inputs = x.unsqueeze(-2)
            if rule == 'ctx_gate':
                inputs = inputs.expand(*routes.shape, x.shape[-1])
            else:
                selected_alpha = alpha.gather(-1, routes).unsqueeze(-1)
                inputs = (inputs + selected_alpha * prior_x.unsqueeze(-2)).to(x.dtype)
            values, counts = dispatch(layer, inputs, routes, per_slot=True)
        else:
            values, counts = dispatch(layer, x, routes, **write_options)
        dispatch_counts = (counts,)
    else:
        if active_gate:
            first, first_counts, shift = dispatch(layer, x, primary, active=(gate, rule))
        else:
            first, first_counts = dispatch(layer, x, primary)
        with _disable_autocast(x.device):
            if active_gate:
                scores = (native + shift).scatter(-1, primary, native.gather(-1, primary))
                top = selected_top if rule in ACTIVE_FIXED_GATES else top_with_primary(scores, primary)
            elif complement_gate:
                scores, top, request_input = complement_routing(
                    native, selected_top, primary, x, router, first.squeeze(-2), gate, rule)
            else:
                scores, top = route_from_primary(native, selected_top, primary, x, first.squeeze(-2), gate, rule)
        partner = partner_of(top, primary)
        second, second_counts = dispatch(layer, x, partner)
        routes = torch.cat((primary, partner), dim=-1)
        values = torch.cat((first, second), dim=-2)
        counts = [a + b for a, b in zip(first_counts, second_counts, strict=True)]
        dispatch_counts = (first_counts, second_counts)
    with _disable_autocast(x.device):
        if mass_gate:
            selected_shift = shift.gather(-1, routes)
            weights = native.gather(-1, routes).softmax(-1) + .25 * (selected_shift - selected_shift.flip(-1))
        elif evidence_gate:
            weights, response_weights = evidence_weights(native, scores, routes)
        elif not (supply_gate or choice_gate):
            selected_scores = scores.gather(-1, routes)
            weights = (vector_mix_weights(selected_scores, routes, x, values, gate, rule)
                       if vector_gate else selected_scores.softmax(dim=-1))
        loads = scores.new_tensor(counts) / (2 * x.shape[0] * x.shape[1])
        native_balance = (history_gate or context_gate or recall_gate or feature_gate
                          or complement_gate or active_gate or evidence_gate)
        balance_scores = native if native_balance else scores
        aux = float(layer.experts) * (loads * balance_scores.softmax(dim=-1).mean(dim=(0, 1))).sum()
        if complement_gate:
            delta = complement_delta(second.squeeze(-2), partner.squeeze(-1), weights, request_input, gate, rule)
    if evidence_gate:
        output = evidence_mixture(values, weights, response_weights, direction, rule)
    else:
        mixture = weights if vector_gate else weights.unsqueeze(-1)
        output = (values * mixture.to(values.dtype)).sum(dim=-2)
    if complement_gate:
        output = output + delta.to(output.dtype)
    if write is not None:
        write.attach(output, values, weights)
    if split is not None:
        split.record_routes(native, routes)
    e66_velocity.record(layer, x, output, routes)
    return output, aux, loads, routes, weights, dispatch_counts


def recall_reader(model):
    if model.reuse_gate in ('rec_half', 'rec_match_half') and not model.training:
        return partial(recall_read, alpha_scale=.5)
    return recall_read


def forward(model, tokens, *, cache=None, trace=False):
    """Run a causal block, prefill with cache=(), or decode one token with a populated cache.

    Cache entries are per-layer (rotated K, V) pairs. History rules also save
    prefix token IDs. Context rules save recent FFN inputs and native scores.
    Cached calls report
    aux, loads and traces over the new tokens. Autocast and grad mode follow the caller.
    """
    rule = 'rec_match' if model.reuse_gate == 'rec_match_half' else model.reuse_gate
    recall_read = recall_reader(model)
    assert model.mode == 'standard' or rule in (*PRIMARY_EXPERT_GATES, *SELECTED_ONLY_FFN_GATES,
                                                *PART_GATES, *ALL_RECALL_GATES)
    needs_attention_context = rule in (*SUPPLY_GATES, *CHOICE_GATES, *FEATURE_GATES)
    history_gate = rule in (*HISTORY_FFN_GATES, 'mass_pair', 'mass_weight')
    context_gate = rule in CONTEXT_FFN_GATES
    read_recall = rule in ALL_READ_GATES
    soft_recall = rule in SOFT_MATCH_GATES
    demand_gate = rule in DEMAND_GATES
    evidence_gate = rule in EVIDENCE_FFN_GATES
    key_steer = rule in KEY_STEER_GATES
    score_steer = rule in SCORE_GATES
    ffn_recall = rule in RECALL_FFN_GATES
    token_cache = history_gate or read_recall or ffn_recall
    base = model.base
    previous_cache = cache.layers if (token_cache or context_gate) and cache else cache
    past = previous_cache[0][0].shape[-2] if previous_cache else 0
    length = tokens.shape[1]
    if cache:
        assert length == 1
    end = past + length
    assert end <= base.span
    history_options = {}
    if token_cache:
        prefix_tokens = torch.cat((cache.tokens, tokens), dim=1) if cache else tokens
    if history_gate:
        history_options['history'] = history_ffn_mask(prefix_tokens, rule)[:, past:end]
    elif rule in MASS_GATES:
        history_options['history'] = torch.ones_like(tokens, dtype=torch.bool)
    read_options = {}
    if (read_recall and not soft_recall) or ffn_recall:
        positions, valid = recall_positions(prefix_tokens, past, rule)
        if rule in CONTEXT_READ_GATES:
            read_options['cue'] = recall_left_cue(prefix_tokens, past, positions, valid, rule)
    cos, sin = base._rope_cos[past:end], base._rope_sin[past:end]
    hidden = base.tok_emb(tokens)
    if soft_recall:
        embeddings = base.tok_emb(prefix_tokens) if past else hidden
        if rule in PRECISION_GATES:
            match = precision_match(embeddings, past, rule, model.adapters[0].adjust)
        else:
            match_rule = 'soft_detach' if key_steer or score_steer or evidence_gate or demand_gate else rule
            match = soft_match(embeddings, past, match_rule)
        del embeddings
    if ffn_recall:
        with torch.no_grad():
            recalled = prior_gate_features(base.tok_emb(prefix_tokens.gather(-1, positions)))
        history_options['recall'] = (recalled, valid)
    aux, loads = [], []
    next_cache = [] if cache is not None else None
    next_ffn = [] if context_gate and cache is not None else None
    if trace:
        all_routes, all_weights, all_counts = [], [], []
    previous = previous_cache or (None,) * base.depth
    write_state = e51_write.active(model, rule) if cache is None else None
    for i, (layer, saved) in enumerate(zip(base.layers, previous, strict=True)):
        gate = None if model.mode == 'standard' else model.adapters[i]
        normalized = layer.norm1(hidden)
        query = layer.attn.q_proj(normalized)
        focus = getattr(gate, 'focus', None)
        if focus is None or focus.part == 'v':
            q = _apply_rotary(heads(layer, query), cos, sin)
            k = _apply_rotary(heads(layer, layer.attn.k_proj(normalized)), cos, sin)
        else:
            key = layer.attn.k_proj(normalized)
            # Correct only the new positions before rotating and appending their keys.
            if focus.part is None:
                query, key = focus(normalized, query, key, match[1], match[2])
            elif focus.part == 'q':
                query = focus.single(normalized, query, match[1], match[2])
            else:
                key = focus.single(normalized, key, match[1], match[2])
            q = _apply_rotary(heads(layer, query), cos, sin)
            k = _apply_rotary(heads(layer, key), cos, sin)
        value = layer.attn.v_proj(normalized)
        if focus is not None and focus.part == 'v':
            value = focus.single(normalized, value, match[1], match[2])
        v = heads(layer, value)
        if saved is not None:
            old_k, old_v = saved
            k = torch.cat((old_k, k), dim=-2)
            v = torch.cat((old_v, v), dim=-2)
        if next_cache is not None:
            next_cache.append((k, v))
        if score_steer:
            attention = score_attention(q, k, v, normalized, gate, rule, match, training=model.training)
        else:
            if key_steer:
                q = steer_query(q, k, normalized, gate, rule, match, training=model.training)
            # With one query and no future keys, the whole cache is visible.
            attention = F.scaled_dot_product_attention(q, k, v, is_causal=saved is None)
            if not key_steer:
                if evidence_gate:
                    corrected = soft_read(attention, v, normalized, gate, 'soft_detach', match, training=model.training)
                    direction = evidence_direction(attention, corrected, layer.attn.o_proj.weight)
                    attention = corrected
                elif demand_gate:
                    attention = demand_read(attention, v, normalized, gate, rule, match, training=model.training)
                elif soft_recall:
                    attention = soft_read(attention, v, normalized, gate, rule, match, training=model.training)
                elif read_recall:
                    attention = recall_read(attention, v, normalized, gate, rule, positions, valid, **read_options)
        read = layer.attn.o_proj(merge_heads(attention))
        attention_context = dict(residual=hidden, read=read) if needs_attention_context else {}
        hidden = hidden + read
        del read
        context_options = {}
        if next_ffn is not None:
            past_ffn = cache.ffn[i] if cache else (None, None)
            context_options = dict(past_ffn=past_ffn, next_ffn=next_ffn)
        if write_state is not None:
            method, layer_seed_base = write_state
            context_options['write_spec'] = (method, layer_seed_base + i)
        if evidence_gate:
            context_options['evidence'] = (direction, match[1])
            ffn_gate, ffn_rule = gate.evidence, rule
        else:
            ffn_gate, ffn_rule = (None, None) if read_recall else (gate, rule)
        split = getattr(gate, 'split', None)
        if split is not None:
            context_options['split'] = split
        moe, layer_aux, layer_loads, routes, weights, counts = sparse_ffn(
            layer, layer.norm2(hidden), ffn_gate, ffn_rule,
            **attention_context, **history_options, **context_options)
        del attention_context
        hidden = hidden + moe
        aux.append(layer_aux)
        loads.append(layer_loads)
        if trace:
            all_routes.append(routes)
            all_weights.append(weights)
            all_counts.append(counts)
    out = dict(logits=base.lm_head(base.final_norm(hidden)), aux=torch.stack(aux).mean(),
               loads=torch.stack(loads), route_probs=None)
    if next_cache is not None:
        layers = tuple(next_cache)
        if token_cache:
            out['cache'] = HistoryCache(layers, prefix_tokens if cache else prefix_tokens.clone())
        elif context_gate:
            out['cache'] = ContextCache(layers, tuple(next_ffn))
        else:
            out['cache'] = layers
    if trace:
        out.update(routes=torch.stack(all_routes), weights=torch.stack(all_weights),
                   dispatch_counts=torch.tensor(all_counts, device=tokens.device, dtype=torch.long))
    return out
