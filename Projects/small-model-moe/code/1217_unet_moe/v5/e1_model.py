"""Train per-layer conditional K gains on the native causal PerLayer model."""
from hashlib import sha256
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

import e16_nested

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from per_layer import _apply_rotary
from pyramid import _disable_autocast


ROUTES = 4
GAIN_SIDES = ('query', 'key', 'value')
CONTENT_GAIN_SIDES = ('source_content', 'read_content')
RANK_GAIN_SIDES = ('query', 'key', *CONTENT_GAIN_SIDES)
QUERY_EXCLUSION_MODES = ('major', 'random', 'minor')
QUERY_EXCLUSION_SEED = 170021
QUERY_EXCLUSION_DEFINITION = (
    'Freeze a basis of the initial native query projection input space. Major and minor take the first '
    'and last right singular vectors from a CPU FP64 SVD. Random uses CPU FP64 reduced QR with seed '
    '170021 plus the config seed and zero-based layer index. The number of rows is max(1, dim // 8). '
    'Energy uses the FP64 basis and initial query weight. The hash covers contiguous FP32 basis bytes. '
    'Project private A onto the orthogonal complement on every forward. Native projections, B and gate inputs are unchanged.'
)
ADVANTAGE_METRICS = ('factual_gain', 'oracle_gain', 'forced_private_gain', 'uniform_gain',
                     'any_private_win', 'prediction_mse', 'best_predicted_gain')


class Continuous(nn.Module):
    def __init__(self, reference, dim, rng, spread):
        super().__init__()
        self.A = nn.Parameter(reference.new_zeros(ROUTES, dim))
        noise = torch.randn(dim, ROUTES, generator=rng, device='cpu')
        self.B = nn.Parameter((spread * noise).to(reference))

    def forward(self, normalized):
        return F.linear(F.linear(normalized, self.A).tanh(), self.B)


class Split(nn.Module):
    def __init__(self, reference, dim, rng, spread, offset, public):
        super().__init__()
        noise = torch.randn(ROUTES - 1, dim, generator=rng, device='cpu')
        self.private = nn.Parameter((offset + spread * noise).to(reference))
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(dim, ROUTES, device='cpu', dtype=torch.float32)
        private = (1. - public) / (ROUTES - 1)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.copy_(torch.tensor([public, *([private] * (ROUTES - 1))], device='cpu').log())
        self.gate.to(device=reference.device)

    def log_gate(self, normalized):
        with _disable_autocast(normalized.device):
            return F.linear(normalized.detach().float(), self.gate.weight.float(), self.gate.bias.float()).log_softmax(-1)

    def bank(self):
        return torch.cat((torch.zeros_like(self.private[:1]), self.private), dim=0)

    @torch.no_grad()
    def select(self, normalized, *, return_choice=False):
        log_gate = self.log_gate(normalized)
        chosen = log_gate.argmax(-1)
        result = self.bank()[chosen], log_gate.exp()
        return (*result, chosen) if return_choice else result

    def select_with_grad(self, normalized, path_grad, cut, *, return_choice=False):
        log_gate = self.log_gate(normalized)
        with _disable_autocast(normalized.device):
            pi = log_gate.exp()
            probabilities = pi.detach()
            chosen = log_gate.argmax(-1)
            eligible = probabilities[..., 0] < cut
            bank = self.bank()
            delta = bank[chosen]
            if path_grad == 'ste':
                correction = (pi - probabilities) @ bank.detach().float()
                delta = delta + correction.to(delta.dtype)
            delta = torch.where(eligible[..., None], delta, delta.detach())
        counts = torch.stack((eligible.sum(), (eligible & (chosen != 0)).sum()))
        result = delta, probabilities, counts
        return (*result, chosen) if return_choice else result


FFN_CONTEXT_MODES = ('members', 'pair')
FFN_CONTEXT_WIDTH = 6
FFN_PAIR_WIDTH = 2
GATE_SIGNALS = ('prior_ffn', 'prior_read')
GATE_SIGNAL_EPS = 1e-6
PAIR_REUSE_GATES = ('ffn_pair_read', 'ffn_pair_input', 'ffn_pair_id')
WEIGHT_REUSE_GATES = ('ffn_weight_read', 'ffn_weight_input', 'ffn_weight_id')
RELATIVE_PAIR_REUSE_GATES = ('ffn_relative_read', 'ffn_relative_input', 'ffn_relative_id')
RELATIVE_WEIGHT_REUSE_GATES = ('ffn_relativeweight_read', 'ffn_relativeweight_input', 'ffn_relativeweight_id')
RELATIVE_REUSE_GATES = (*RELATIVE_PAIR_REUSE_GATES, *RELATIVE_WEIGHT_REUSE_GATES)
PRIMARY_EXPERT_GATES = (*PAIR_REUSE_GATES, *WEIGHT_REUSE_GATES, *RELATIVE_REUSE_GATES)
VECTOR_GATES = ('ffmix_value', 'ffmix_input', 'ffmix_scalar', 'ffmix_bias')
SUPPLY_GATES = ('supply_read', 'supply_mix', 'supply_static', 'supply_shared', 'supply_self')
CHOICE_GATES = ('choose_cross', 'choose_input', 'choose_static', 'choose_noise')
HISTORY_FFN_GATES = ('hist_pair', 'hist_weight', 'hist_static', 'hist_lag', 'hist_all')
CONTEXT_FFN_GATES = ('ctx_pair', 'ctx_weight', 'ctx_input', 'ctx_gate', 'ctx_share', 'ctx_lag')
MASS_GATES = ('mass_pair', 'mass_weight', 'mass_all', 'mass_fixed_all')
FEATURE_GATES = ('feat_pair', 'feat_fixed', 'feat_select', 'feat_shared', 'feat_self', 'feat_static')
COMPLEMENT_GATES = ('cmp_pair', 'cmp_fixed', 'cmp_input', 'cmp_input_fixed', 'cmp_static', 'cmp_atten')
ACTIVE_GATES = ('act_pair', 'act_fixed', 'act_input', 'act_output', 'act_bias', 'act_input_fixed')
ACTIVE_INPUT_GATES = ('act_input', 'act_input_fixed')
ACTIVE_FIXED_GATES = ('act_fixed', 'act_input_fixed')
SELECTED_ONLY_FFN_GATES = (*VECTOR_GATES, *SUPPLY_GATES, *CHOICE_GATES, *HISTORY_FFN_GATES,
                           *CONTEXT_FFN_GATES, *MASS_GATES, *FEATURE_GATES, *COMPLEMENT_GATES, *ACTIVE_GATES)
PART_GATES = ('part_split', 'part_tied', 'part_weight', 'part_cross')
RECALL_READ_GATES = ('rec_head', 'rec_tied', 'rec_bias', 'rec_lag')
CONTEXT_READ_GATES = ('rec_match', 'rec_placebo', 'rec_present')
SOFT_READ_GATES = ('soft_bind', 'soft_detach', 'soft_plain', 'soft_bias', 'soft_align', 'soft_blind', 'soft_full')
PRECISION_GATES = ('prec_both', 'prec_query', 'prec_relation', 'prec_global', 'prec_short', 'prec_stop')
SOFT_WRITE_GATES = ('soft_no_bank', 'soft_no_scale', 'soft_forward')
SEPARATE_GATES = ('sep_dual', 'sep_add', 'sep_scale', 'sep_tied', 'sep_conf', 'sep_conf_full')
SEPARATE_CONF_GATES = ('sep_conf', 'sep_conf_full')
SEPARATE_DUAL_GATES = ('sep_dual', 'sep_tied', *SEPARATE_CONF_GATES)
KEY_STEER_GATES = ('pull_key', 'pull_live', 'pull_prev', 'pull_const')
SCORE_GATES = ('score_local', 'score_spread', 'score_prev', 'score_gram')
EVIDENCE_FFN_GATES = ('ev_plane', 'ev_fixed', 'ev_scalar', 'ev_rotate', 'ev_hidden')
DEMAND_GATES = ('need_live', 'need_ce', 'need_roll', 'need_bias', 'need_fixed', 'need_post')
SOFT_MATCH_GATES = (*SOFT_READ_GATES, *PRECISION_GATES, *SOFT_WRITE_GATES, *SEPARATE_GATES,
                    *KEY_STEER_GATES, *SCORE_GATES, *EVIDENCE_FFN_GATES, *DEMAND_GATES)
CUE_READ_GATES = (*CONTEXT_READ_GATES, *SOFT_MATCH_GATES)
ALL_READ_GATES = (*RECALL_READ_GATES, *CUE_READ_GATES, 'rec_half', 'rec_match_half')
RECALL_FFN_GATES = ('rec_pair', 'rec_weight', 'rec_input', 'rec_wrong')
RECALL_GATES = (*RECALL_READ_GATES, *RECALL_FFN_GATES)
ALL_RECALL_GATES = (*ALL_READ_GATES, *RECALL_FFN_GATES)
FFN_REUSE_GATES = ('ffn', 'ffn_proxy', 'ffn_gain', *PRIMARY_EXPERT_GATES, *SELECTED_ONLY_FFN_GATES,
                   *PART_GATES, *RECALL_FFN_GATES)
HISTORY_REUSE_GATES = ('query_seen', 'query_lag')
HISTORY_QUERY_GATES = (*HISTORY_REUSE_GATES, 'query_seen_bias')
REUSE_GATES = ('query', 'key', *FFN_REUSE_GATES, *HISTORY_QUERY_GATES, *ALL_READ_GATES)


def seen_in_prefix(tokens):
    """Mark occurrences after the first within each row."""
    values, positions = tokens.sort(dim=-1, stable=True)
    # Stable sorting keeps equal tokens in their original time order.
    repeated = torch.cat((torch.zeros_like(values[:, :1], dtype=torch.bool),
                          values[:, 1:] == values[:, :-1]), dim=-1)
    return torch.empty_like(repeated).scatter_(-1, positions, repeated)


def prior_gate_features(output):
    signal = output.detach().float()
    return signal * (signal.square().mean(-1, keepdim=True) + GATE_SIGNAL_EPS).rsqrt()


def active_gate_inputs(site, dim, hidden):
    return dim if site in (*ACTIVE_INPUT_GATES, 'act_output') else hidden


def reuse_gate_size(site, heads, experts):
    if site in SEPARATE_DUAL_GATES:
        return 2 * heads
    if site in ACTIVE_GATES:
        return experts * experts
    return experts if site in FFN_REUSE_GATES else heads


def scale_reuse_heads(activation, shift):
    with _disable_autocast(activation.device):
        gain = 1. + shift.transpose(1, 2).unsqueeze(-1)
        dtype = torch.float64 if activation.dtype == torch.float64 else torch.float32
        return (activation.to(dtype) * gain).to(activation.dtype)


def ffn_pair_features(multi_hot, mode, dim):
    members = multi_hot.detach() - .5
    if mode == 'members':
        pair = members.new_zeros((*members.shape[:-1], FFN_PAIR_WIDTH))
    else:
        ab_cd = members[..., 0] == members[..., 1]
        ac_bd = members[..., 0] == members[..., 2]
        cosine = 1.5 * ab_cd.to(members.dtype) - .5
        sine = (ac_bd.to(members.dtype) * 2. - 1.) * (math.sqrt(3.) / 2.)
        pair = torch.stack((cosine, sine.masked_fill(ab_cd, 0.)), dim=-1)
    return torch.cat((members, pair), dim=-1) * math.sqrt(dim / 2.)


def query_exclusion_dim(dim):
    return max(1, dim // 8)


def query_basis_sha256(basis):
    return sha256(basis.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def initial_query_basis(weight, method, seed, layer):
    begin = perf_counter()
    with _disable_autocast(torch.device('cpu')):
        query = weight.detach().to(device='cpu', dtype=torch.float64)
        dim = query.shape[1]
        k = query_exclusion_dim(dim)
        if method == 'random':
            generator = torch.Generator(device='cpu').manual_seed(QUERY_EXCLUSION_SEED + seed + layer)
            noise = torch.randn(dim, k, dtype=torch.float64, device='cpu', generator=generator)
            basis = torch.linalg.qr(noise, mode='reduced').Q.T
        else:
            vh = torch.linalg.svd(query, full_matrices=False).Vh
            basis = vh[:k] if method == 'major' else vh[-k:]
        energy = float((query @ basis.T).square().sum() / query.square().sum())
        basis = basis.float().contiguous()
    record = dict(layer=layer, k=k, buffer_elements=basis.numel(), energy_fraction=energy,
                  sha256=query_basis_sha256(basis), build_seconds=perf_counter() - begin)
    return basis, record


def check_query_basis_load(module, state, prefix, *_):
    saved = state[prefix + 'query_excluded_basis']
    assert saved.dtype == torch.float32
    current = module.query_excluded_basis.detach().cpu().contiguous()
    torch.testing.assert_close(saved.cpu().contiguous().view(torch.int32), current.view(torch.int32),
                               atol=0, rtol=0, msg=f'{prefix}frozen query basis differs')


class ResidualKey(nn.Module):
    def __init__(self, reference, dim, rank, rng, spread, mode, *, context_width=0):
        super().__init__()
        self.mode = mode
        a = torch.randn(ROUTES - 1, rank, dim, generator=rng, device='cpu') / math.sqrt(dim)
        b = torch.randn(ROUTES - 1, rank, dim, generator=rng, device='cpu') * (spread / math.sqrt(rank))
        self.private = nn.Parameter(torch.stack((a, b), dim=1).to(reference))
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(dim + context_width, ROUTES, device='cpu', dtype=torch.float32)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.zero_()
        self.gate.to(device=reference.device)
        self.register_buffer('query_excluded_basis', None)

    def forward(self, normalized, *, ste=False, cut=.95, ffn_features=None, group_routes=False,
                prior_output=None):
        probabilities = counts = chosen = None
        with _disable_autocast(normalized.device):
            if prior_output is None:
                gate_input = normalized.detach().float()
            else:
                gate_input = prior_gate_features(prior_output)
            if ffn_features is not None:
                gate_input = torch.cat((gate_input, ffn_features.detach().float()), dim=-1)
            scores = F.linear(gate_input, self.gate.weight.float(), self.gate.bias.float())
            if self.mode == 'continuous':
                alpha = ((scores[..., 1:] - scores[..., :1]) / 4.).tanh()
                if group_routes:
                    chosen = scores.detach().argmax(-1)
            else:
                log_gate = scores.log_softmax(-1)
                pi = log_gate.exp()
                probabilities = pi.detach()
                chosen = log_gate.argmax(-1)
                alpha = F.one_hot(chosen, ROUTES)[..., 1:].to(pi.dtype)
                if ste:
                    # At the fixed .95 cut any private winner is eligible. For
                    # public winners only the gate can receive residual credit.
                    eligible = probabilities[..., 0] < cut
                    correction = (pi - probabilities)[..., 1:]
                    alpha = alpha + correction.masked_fill(~eligible[..., None], 0.)
                    counts = torch.stack((eligible.sum(), (eligible & (chosen != 0)).sum()))
        a, b = self.private.unbind(dim=1)
        a_flat = a.flatten(0, 1)
        if self.query_excluded_basis is not None:
            with _disable_autocast(a.device):
                basis = self.query_excluded_basis.to(dtype=a.dtype)
                a_flat = a_flat - (a_flat @ basis.T) @ basis
        projected = F.linear(normalized, a_flat).unflatten(-1, (ROUTES - 1, -1))
        weighted = projected * alpha.to(projected.dtype).unsqueeze(-1)
        residual = F.linear(weighted.flatten(-2), b.flatten(0, 1).transpose(0, 1))
        return residual, probabilities, counts, chosen


def linear(module, x, detached):
    weight = module.weight.detach() if detached else module.weight
    return F.linear(x, weight)


def rms(module, x, detached):
    if not detached:
        return module(x)
    # Match the native RMSNorm's cast and multiplication order.
    work = x if x.dtype == torch.float64 else x.float()
    inverse = torch.rsqrt(work.pow(2).mean(-1, keepdim=True) + module.eps)
    return (work * inverse * module.weight.detach().to(work.dtype)).to(x.dtype)


def heads(layer, x):
    return x.unflatten(-1, (layer.heads, layer.head_dim)).transpose(-3, -2)


def merge_heads(x):
    return x.transpose(-3, -2).flatten(-2)


def gain_query(layer, q, delta):
    return q * (1. + heads(layer, delta).to(q.dtype))


def gain_content(layer, activation, residual):
    with _disable_autocast(activation.device):
        multiplier = 1. + residual.float().tanh()
    return activation * heads(layer, multiplier).to(activation.dtype)


def primary_expert(native_scores):
    native_top = native_scores.topk(2, dim=-1, sorted=False).indices
    primary_slot = native_scores.gather(-1, native_top).argmax(-1, keepdim=True)
    return native_top, native_top.gather(-1, primary_slot)


def pair_routing(native_scores, x, values, gate, rule):
    native_top, primary = primary_expert(native_scores)
    primary_value = None
    if rule.endswith('_read'):
        index = primary[..., None].expand(*primary.shape, x.shape[-1])
        primary_value = values.detach().gather(-2, index).squeeze(-2)
    return route_from_primary(native_scores, native_top, primary, x, primary_value, gate, rule)


def route_from_primary(native_scores, native_top, primary, x, primary_value, gate, rule):
    is_primary = torch.zeros_like(native_scores, dtype=torch.bool).scatter_(-1, primary, True)
    if rule.endswith('_read'):
        features = prior_gate_features(primary_value)
    elif rule.endswith('_input'):
        features = prior_gate_features(x)
    else:
        features = F.pad(is_primary.float(), (0, x.shape[-1] - native_scores.shape[-1]))
        features = features * math.sqrt(x.shape[-1])
    shift = .5 * F.linear(features, gate.weight.float(), gate.bias.float()).tanh()
    if rule in RELATIVE_REUSE_GATES:
        reference = native_scores.detach().float().masked_fill(is_primary, -torch.inf)
        correction = (reference + shift).logsumexp(-1, keepdim=True) - reference.logsumexp(-1, keepdim=True)
        shift = shift - correction
    scores = torch.where(is_primary, native_scores, native_scores + shift)
    if rule in (*WEIGHT_REUSE_GATES, *RELATIVE_WEIGHT_REUSE_GATES):
        return scores, native_top
    return scores, top_with_primary(scores, primary)


def top_with_primary(scores, primary):
    top = scores.topk(2, dim=-1, sorted=False).indices
    # Keep the existing order if the primary is present. Otherwise retain
    # the highest-scoring candidate as the partner.
    keep = top.eq(primary).any(-1, keepdim=True)
    replace = scores.gather(-1, top).argmin(-1, keepdim=True)
    return torch.where(keep, top, top.scatter(-1, replace, primary))


def finish(layer, h, attention, *, detached, ffn_selection=None, gate_signal=None, gate_output=None,
           router_shift=None, router_rule='ffn', router_gate=None):
    """Run the native raw Top-2 FFN with the original expert arithmetic."""
    read = linear(layer.attn.o_proj, merge_heads(attention), detached)
    h = h + read
    if gate_signal == 'prior_read':
        gate_output[:] = [read.detach()]
    del read
    x = rms(layer.norm2, h, detached)
    w1, w2 = layer.expert_w1, layer.expert_w2
    router = layer.router.weight
    if detached:
        w1, w2, router = w1.detach(), w2.detach(), router.detach()
    expanded = x.reshape(-1, layer.dim).unsqueeze(0).expand(layer.experts, -1, -1)
    hidden = F.gelu(torch.bmm(expanded, w1))
    values = torch.bmm(hidden, w2).transpose(0, 1).reshape(*x.shape[:-1], layer.experts, layer.dim)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    with _disable_autocast(x.device):
        native_scores = F.linear(x.to(dtype), router.to(dtype))
        if router_gate is not None:
            scores, top = pair_routing(native_scores, x, values, router_gate, router_rule)
        else:
            scores = native_scores
            if router_shift is not None and router_rule != 'ffn_gain':
                scores = native_scores + router_shift
            top = scores.topk(2, dim=-1, largest=True, sorted=False).indices
        probs = scores.softmax(dim=-1) if not detached else None
        proxy = router_rule == 'ffn_proxy' and torch.is_grad_enabled() and router_shift.requires_grad
        weight_scores = native_scores + router_shift.detach() if proxy else scores
        weights = torch.zeros_like(scores).scatter(-1, top, weight_scores.gather(-1, top).softmax(dim=-1))
        if proxy:
            # Only the added gate sees the dense-mixture gradient. Form the exact
            # zero before adding it to the factual weights, then cast for the read.
            dense = (native_scores.detach() + router_shift).softmax(dim=-1)
            weights = weights + (dense - dense.detach())
        elif router_rule == 'ffn_gain':
            weights = weights * (1. + router_shift)
        if not detached:
            with torch.no_grad():
                selected = torch.zeros_like(scores).scatter_(-1, top, 1.)
                loads = selected.sum(dim=(0, 1)) / float(x.shape[0] * x.shape[1] * 2)
                if ffn_selection is not None:
                    ffn_selection[:] = [selected]
            aux = float(layer.experts) * (loads.detach() * probs.mean(dim=(0, 1))).sum()
        else:
            aux = loads = None
    moe = (values * weights.to(values.dtype).unsqueeze(-1)).sum(dim=-2)
    if gate_signal == 'prior_ffn':
        gate_output[:] = [moe.detach()]
    return h + moe, aux, loads


def probe_attention(q, cached_k, cached_v, positions, self_k=None, self_v=None):
    """Use shared prefix K/V and replace the self entry for each independent trial."""
    batch, routes, n_heads, selected, width = q.shape
    length = cached_k.shape[-2]
    causal = torch.arange(length, device=q.device) <= positions[:, None]
    if self_k is None:
        # The probe layer has factual self K/V. Pack routes into the query axis
        # so the attention kernel reads one copy of the factual K/V banks.
        packed = q.transpose(1, 2).flatten(2, 3)
        mask = causal.repeat(routes, 1)
        read = F.scaled_dot_product_attention(packed, cached_k, cached_v, attn_mask=mask)
        return read.unflatten(2, (routes, selected)).transpose(1, 2)

    # Accumulate the upper-layer score and value reductions in FP32 under
    # autocast, then round the attention result before the native O projection.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    with _disable_autocast(q.device):
        work = q.to(dtype)
        packed = work.transpose(1, 2).flatten(2, 3)
        scale = width ** -.5
        scores = (packed @ cached_k.to(dtype).transpose(-1, -2)).mul(scale)
        scores = scores.unflatten(2, (routes, selected)).transpose(1, 2)
        self_score = (work * self_k.to(dtype)).sum(dim=-1, keepdim=True) * scale
        index = positions.view(1, 1, 1, selected, 1).expand(batch, routes, n_heads, selected, 1)
        scores = scores.scatter(-1, index, self_score).masked_fill(~causal, -torch.inf)
        probability = scores.softmax(dim=-1)
        self_probability = probability.gather(-1, index)
        prefix = probability.scatter(-1, index, 0.).transpose(1, 2).flatten(2, 3)
        read = (prefix @ cached_v.to(dtype)).unflatten(2, (routes, selected)).transpose(1, 2)
        read = read + self_probability * self_v.to(dtype)
    return read.to(q.dtype)


class E1(nn.Module):
    def __init__(self, base, mode, seed=1, spread=.25, offset=-.25, public=.55, *, gain_side='query',
                 residual_rank=None, ffn_context=None, exclude_query=None, mass_rule=None, gate_signal=None,
                 reuse_gate=None, ffn_execution=None):
        super().__init__()
        assert mode in ('standard', 'continuous', 'split')
        if ffn_execution is not None:
            assert ffn_execution == 'selected'
            assert mode == 'standard' or reuse_gate in (*PRIMARY_EXPERT_GATES, *SELECTED_ONLY_FFN_GATES,
                                                        *PART_GATES, *ALL_RECALL_GATES)
        self.ffn_execution = ffn_execution
        allowed_sides = GAIN_SIDES if residual_rank is None else RANK_GAIN_SIDES
        assert gain_side in allowed_sides and (mode != 'standard' or gain_side == 'query')
        self.gain_side = gain_side
        self.residual_rank = residual_rank
        self.ffn_context = ffn_context
        self.mass_rule = mass_rule
        self.gate_signal = gate_signal
        self.reuse_gate = reuse_gate
        if reuse_gate == 'rec_match_half':
            reuse_gate = 'rec_match'
        if reuse_gate is not None:
            assert reuse_gate in REUSE_GATES and mode == 'continuous'
            assert residual_rank is None and gain_side == 'query'
            assert ffn_context is None and exclude_query is None and mass_rule is None
            assert gate_signal is None or gate_signal in (*GATE_SIGNALS, 'constant')
            if reuse_gate in HISTORY_QUERY_GATES:
                assert gate_signal is None
            if reuse_gate in (*PRIMARY_EXPERT_GATES, *SELECTED_ONLY_FFN_GATES):
                assert gate_signal is None and base.experts == ROUTES
            if reuse_gate in SELECTED_ONLY_FFN_GATES:
                assert ffn_execution == 'selected'
            if reuse_gate in PART_GATES:
                assert ffn_execution == 'selected' and gate_signal is None and base.experts == ROUTES
                assert base.dim % 2 == base.hidden % 2 == 0
            if reuse_gate in ALL_RECALL_GATES:
                assert ffn_execution == 'selected' and gate_signal is None
                if reuse_gate in (*RECALL_FFN_GATES, *SOFT_MATCH_GATES):
                    assert base.experts == ROUTES
        elif gate_signal is not None:
            assert gate_signal in GATE_SIGNALS
            assert residual_rank == 4 and gain_side in ('query', 'key')
            assert ffn_context is None and mass_rule is None
        if mass_rule is not None:
            assert mass_rule in e16_nested.NESTED_MODES
            assert residual_rank == 4 and gain_side == 'key' and ffn_context is None and exclude_query is None
        if exclude_query is not None:
            assert exclude_query in QUERY_EXCLUSION_MODES
            assert gain_side == 'query' and residual_rank == 4 and ffn_context is None
        if ffn_context is not None:
            assert ffn_context in FFN_CONTEXT_MODES and base.experts == 4
            assert residual_rank is not None and gain_side == 'query'
        assert base.balance == 'aux' and base.topk == 2 and base.route == 'flat'
        assert base.rotary and base.rotary_layers == 'r' * base.depth and base.match == 'gg'
        assert not base.lexical and all(value is None for value in (
            base.first_window, base.condition, base.coupling, base.relation, base.last_phase, base.scales))
        assert all(layer.content_path == 'native' for layer in base.layers)
        self.base, self.mode = base, mode
        rng = torch.Generator(device='cpu').manual_seed(seed)
        reference = base.tok_emb.weight
        self.adapters = nn.ModuleList()
        if residual_rank is not None:
            assert mode in ('continuous', 'split') and public == .25 and offset == 0.
            self.adapters.extend(
                ResidualKey(reference, base.dim, residual_rank, rng, spread, mode,
                            context_width=FFN_CONTEXT_WIDTH if ffn_context is not None and index else 0)
                for index in range(base.depth))
        elif reuse_gate is not None:
            width = reuse_gate_size(reuse_gate, base.heads, base.experts)
            inputs = (active_gate_inputs(reuse_gate, base.dim, base.hidden) if reuse_gate in ACTIVE_GATES else
                      base.dim + (reuse_gate in CUE_READ_GATES))
            with torch.random.fork_rng(devices=[]):
                self.adapters.extend(nn.Linear(inputs, width, device='cpu', dtype=torch.float32)
                                     for _ in base.layers)
                if reuse_gate in EVIDENCE_FFN_GATES:
                    for gate in self.adapters:
                        gate.evidence = nn.Linear(base.dim, base.experts, bias=True, device='cpu', dtype=torch.float32)
                if reuse_gate in DEMAND_GATES:
                    for gate in self.adapters:
                        gate.demand = nn.Linear(base.dim + 4, 1, device='cpu', dtype=torch.float32)
                if reuse_gate in PRECISION_GATES:
                    self.adapters[0].adjust = nn.Linear(base.dim + 4, 4, device='cpu', dtype=torch.float32)
            if reuse_gate in SEPARATE_CONF_GATES:
                for gate in self.adapters:
                    gate.relation = nn.Parameter(gate.weight.new_zeros(width))
            with torch.no_grad():
                for gate in self.adapters:
                    for parameter in gate.parameters():
                        parameter.zero_()
                    gate.to(device=reference.device)
        elif mode == 'continuous':
            self.adapters.extend(Continuous(reference, base.dim, rng, spread) for _ in base.layers)
        elif mode == 'split':
            assert .25 <= public < 1.
            self.adapters.extend(Split(reference, base.dim, rng, spread, offset, public) for _ in base.layers)

        if exclude_query is not None:
            records = []
            for index, (layer, adapter) in enumerate(zip(base.layers, self.adapters, strict=True)):
                basis, record = initial_query_basis(layer.attn.q_proj.weight, exclude_query, seed, index)
                adapter.query_excluded_basis = basis.to(device=reference.device)
                if hasattr(adapter, 'register_load_state_dict_pre_hook'):
                    adapter.register_load_state_dict_pre_hook(check_query_basis_load)
                else:
                    adapter._register_load_state_dict_pre_hook(check_query_basis_load, with_module=True)
                records.append(record)
            self.query_exclusion = dict(method=exclude_query, definition=QUERY_EXCLUSION_DEFINITION, layers=records)

    def adapter_parameters(self, layer):
        return iter(()) if self.mode == 'standard' else self.adapters[layer].parameters()

    def forward(self, x, probe_layer=None, positions=None, *, path_grad=None, cut=.95, trace_choices=False,
                mass_bootstrap=False):
        assert not mass_bootstrap or (self.training and self.mass_rule is not None)
        if self.ffn_execution == 'selected':
            assert probe_layer is None and positions is None and path_grad is None
            import e32_sparse

            return e32_sparse.forward(self, x)
        mass_mode = 'free' if mass_bootstrap else self.mass_rule
        factual_grad = self.training and self.mode == 'split' and path_grad is not None
        low_rank = self.residual_rank is not None
        residual_query = low_rank and self.gain_side == 'query'
        if low_rank:
            assert probe_layer is None and positions is None, 'low-rank residuals disable trials'
            assert not factual_grad or (path_grad == 'ste' and cut == .95)
        if self.mode == 'standard':
            return dict(self.base(x), route_probs=None)
        probing = self.training and self.mode == 'split' and probe_layer is not None
        if probing:
            assert self.gain_side == 'query', 'counterfactual trials operate on queries only'
            assert positions is not None and positions.ndim == 1
            assert 0 <= probe_layer < self.base.depth
            positions = positions.to(device=x.device)
        length = x.shape[1]
        cos, sin = self.base._rope_cos[:length], self.base._rope_sin[:length]
        h = self.base.tok_emb(x)
        aux, loads, probabilities, cache = [], [], [], []
        factual_counts, choices, mass_groups = [], [], []
        choice_options = dict(return_choice=True) if trace_choices else {}
        ffn_selection = [] if self.ffn_context is not None else None
        gate_output = []
        prior_signal = self.gate_signal in GATE_SIGNALS
        history = None
        if self.reuse_gate in HISTORY_QUERY_GATES:
            history = seen_in_prefix(x)
            if self.reuse_gate == 'query_lag':
                history = torch.cat((torch.zeros_like(history[:, :1]), history[:, :-1]), dim=-1)
            history = history.unsqueeze(-1)
        for index, (layer, adapter) in enumerate(zip(self.base.layers, self.adapters, strict=True)):
            normalized = layer.norm1(h)
            query = layer.attn.q_proj(normalized)
            if not residual_query:
                q = _apply_rotary(heads(layer, query), cos, sin)
            key = layer.attn.k_proj(normalized)
            if low_rank:
                context = {}
                if mass_mode is not None:
                    context['group_routes'] = True
                    k0 = _apply_rotary(heads(layer, key), cos, sin)
                if ffn_selection is not None and index:
                    context['ffn_features'] = ffn_pair_features(ffn_selection[0], self.ffn_context, self.base.dim)
                if prior_signal and index:
                    context['prior_output'] = gate_output.pop()
                residual, probs, counts, chosen = adapter(normalized, ste=factual_grad, cut=cut, **context)
                if residual_query:
                    query = query + residual.to(query.dtype)
                    q = _apply_rotary(heads(layer, query), cos, sin)
                elif self.gain_side == 'key':
                    key = key + residual.to(key.dtype)
                if self.mode == 'split':
                    probabilities.append(probs)
                    if factual_grad:
                        factual_counts.append(counts)
                    if trace_choices:
                        choices.append(chosen)
            k = _apply_rotary(heads(layer, key), cos, sin)
            v = heads(layer, layer.attn.v_proj(normalized))
            router_options = {}
            if self.reuse_gate in PRIMARY_EXPERT_GATES:
                router_options = dict(router_gate=adapter, router_rule=self.reuse_gate)
            elif self.reuse_gate is not None:
                with _disable_autocast(normalized.device):
                    if self.gate_signal == 'constant' or self.reuse_gate == 'query_seen_bias':
                        features = torch.zeros_like(normalized, dtype=torch.float32)
                    elif prior_signal and index:
                        features = prior_gate_features(gate_output.pop())
                    else:
                        features = normalized.detach().float()
                    shift = .5 * F.linear(features, adapter.weight.float(), adapter.bias.float()).tanh()
                if self.reuse_gate == 'query':
                    q = scale_reuse_heads(q, shift)
                elif self.reuse_gate == 'key':
                    k = scale_reuse_heads(k, shift)
                elif history is not None:
                    q = scale_reuse_heads(q, shift.masked_fill(~history, 0.))
                else:
                    router_options = dict(router_shift=shift, router_rule=self.reuse_gate)
            elif not low_rank and self.mode == 'split':
                if factual_grad:
                    selection = adapter.select_with_grad(normalized, path_grad, cut, **choice_options)
                    factual_counts.append(selection[2])
                else:
                    selection = adapter.select(normalized, **choice_options)
                delta, probs = selection[:2]
                probabilities.append(probs)
                if trace_choices:
                    choices.append(selection[-1])
            elif not low_rank:
                delta = adapter(normalized)
            if probing and index >= probe_layer:
                cache.append((h.detach(), k.detach(), v.detach()))
            if not low_rank and self.reuse_gate is None:
                # A source-side gain stays at its own causal K/V position.
                if self.gain_side == 'query':
                    q = gain_query(layer, q, delta)
                elif self.gain_side == 'key':
                    k = gain_query(layer, k, delta)
                else:
                    v = gain_query(layer, v, delta)
            if self.gain_side == 'source_content':
                v = gain_content(layer, v, residual)
            if mass_mode is None:
                attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                groups = chosen.detach()
                attention = e16_nested.nested_read(q, k0, k, v, groups, mass_mode)
                if trace_choices:
                    mass_groups.append(groups)
            if self.gain_side == 'read_content':
                attention = gain_content(layer, attention, residual)
            has_next = index + 1 < self.base.depth
            selection = ffn_selection if has_next else None
            gate_options = (dict(gate_signal=self.gate_signal, gate_output=gate_output)
                            if has_next and prior_signal else {})
            h, layer_aux, layer_loads = finish(layer, h, attention, detached=False, ffn_selection=selection,
                                                **gate_options, **router_options)
            aux.append(layer_aux)
            loads.append(layer_loads)
        out = dict(logits=self.base.lm_head(self.base.final_norm(h)), aux=torch.stack(aux).mean(),
                   loads=torch.stack(loads), route_probs=torch.stack(probabilities) if probabilities else None)
        if choices:
            out['route_choices'] = torch.stack(choices)
        if mass_groups:
            out['mass_groups'] = torch.stack(mass_groups)
        if factual_grad:
            out['factual_counts'] = torch.stack(factual_counts)
        if probing:
            trial, log_gate = self._trials(probe_layer, positions, cache, cos, sin)
            out.update(trial_logits=trial, trial_log_gate=log_gate)
        return out

    def _trials(self, probe_layer, positions, cache, cos, sin):
        h = cache[0][0].index_select(1, positions)
        cos, sin = cos.index_select(0, positions), sin.index_select(0, positions)
        for index, (_, k, v) in enumerate(cache, probe_layer):
            layer, adapter = self.base.layers[index], self.adapters[index]
            normalized = rms(layer.norm1, h, True)
            attn = layer.attn
            q = _apply_rotary(heads(layer, linear(attn.q_proj, normalized, True)), cos, sin)
            if index == probe_layer:
                log_gate = adapter.log_gate(normalized)
                delta = adapter.bank()[None, :, None, :]
                q = gain_query(layer, q.unsqueeze(1), delta)
                attention = probe_attention(q, k, v, positions)
                h = h.unsqueeze(1)
            else:
                delta, _ = adapter.select(normalized)
                q = gain_query(layer, q, delta)
                self_k = _apply_rotary(heads(layer, linear(attn.k_proj, normalized, True)), cos, sin)
                self_v = heads(layer, linear(attn.v_proj, normalized, True))
                attention = probe_attention(q, k, v, positions, self_k, self_v)
            h, _, _ = finish(layer, h, attention, detached=True)
        logits = linear(self.base.lm_head, rms(self.base.final_norm, h, True), True)
        return logits.transpose(1, 2), log_gate


def split_loss(out, y_slice, keep_slice, cut=.95, *, advantage_scale=None, public=.55):
    """Use the full supervised denominator while masking high-public-prior writes."""
    logits, log_gate = out['trial_logits'], out['trial_log_gate']
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    target = y_slice[..., None, None].expand(*y_slice.shape, ROUTES, 1)
    log_y = logits.to(dtype).log_softmax(-1).gather(-1, target).squeeze(-1)
    gate_for_k = log_gate if advantage_scale is None else log_gate.detach()
    joint = gate_for_k + log_y
    supervised = keep_slice.sum()
    denominator = supervised.clamp_min(1)
    admit = keep_slice & (log_gate[..., 0].detach().exp() < cut)
    nll = -joint.logsumexp(-1)
    objective = nll.masked_fill(~admit, 0.).sum() / denominator
    with torch.no_grad():
        posterior = joint.softmax(-1)
        disagreement = log_gate.argmax(-1) != posterior.argmax(-1)
        stats = dict(admitted=admit.sum(), supervised=supervised,
                     mean_posterior_public=posterior[..., 0].masked_fill(~keep_slice, 0.).sum() / denominator,
                     disagreement=(disagreement & keep_slice).sum() / denominator,
                     mixture_nll=nll.masked_fill(~keep_slice, 0.).sum() / denominator)
    if advantage_scale is None:
        return objective, stats

    prior_gap = math.log(((1. - public) / (ROUTES - 1)) / public)
    predicted = advantage_scale * ((log_gate[..., 1:] - log_gate[..., :1]) - prior_gap)
    gain = log_y.detach() - log_y.detach()[..., :1]
    mse = (predicted - gain[..., 1:]).square().mean(-1)
    advantage = (mse / (2. * advantage_scale)).masked_fill(~admit, 0.).sum() / denominator
    with torch.no_grad():
        factual = gain.gather(-1, log_gate.argmax(-1, keepdim=True)).squeeze(-1)
        best_predicted = predicted.amax(-1).clamp_min(0.)
        diagnostics = (factual, gain.amax(-1), gain[..., 1:].mean(-1),
                       gain.logsumexp(-1) - math.log(ROUTES), gain[..., 1:].amax(-1) > 0.,
                       mse, best_predicted)
        stats.update(probe_nll=objective.detach(), advantage_raw=advantage.detach())
        stats.update({key: value.masked_fill(~keep_slice, 0).sum() / denominator
                      for key, value in zip(ADVANTAGE_METRICS, diagnostics, strict=True)})
    return objective + advantage, stats
