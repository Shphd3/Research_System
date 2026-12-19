"""Add a causal query-to-evidence relation to projected fused attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from v06 import ROUTES, _zero_linear
from v07 import V07


LINKS = ('token', 'context', 'local', 'score', 'learned')
OFFSETS = (0, 1, 2)
COEFFICIENTS = ('gate', 'fixed')
VIEWS = ('prefix+scores', 'prefix+prediction')


class V10(V07):
    """Use V07 gains and add one headwise bias before the causal softmax."""

    def __init__(self, base, feature_dim, *, link, offset, coefficient, seed=1, p0=.55):
        assert link in LINKS and type(offset) is int and offset in OFFSETS and coefficient in COEFFICIENTS
        super().__init__(base, 'fused', feature_dim=feature_dim, seed=seed, p0=p0,
                         center=1., jitter=0., site='projected', credit='native')
        self.link, self.offset, self.coefficient = link, offset, coefficient
        self.B = nn.Parameter(self.delta.new_zeros(ROUTES if coefficient == 'gate' else 1, base.heads))

    def optimizer_groups(self):
        groups = super().optimizer_groups()
        gain, = (group for group in groups if group['name'] == 'gain')
        gain['params'].append(self.B)
        return groups

    def relation(self, ctx, probabilities):
        """Return [batch, query, evidence] with invalid anchors set to zero."""
        if self.link == 'token':
            tokens = ctx.tokens
            similarity = tokens.unsqueeze(-1) == tokens.unsqueeze(-2)
        else:
            if self.link == 'context':
                vectors = ctx.G
            elif self.link == 'local':
                vectors = ctx.F
            elif self.link == 'score':
                vectors = ctx.scores - ctx.scores.mean(dim=-1, keepdim=True)
            else:
                vectors = probabilities
            unit = F.normalize(vectors, dim=-1)
            similarity = unit @ unit.transpose(-1, -2)
        # Evidence column j uses the original similarity column j - offset.
        missing = similarity.new_zeros(*similarity.shape[:-1], self.offset)
        return torch.cat((missing, similarity), dim=-1)[..., :ctx.tokens.shape[1]]

    def coefficients(self, probabilities):
        if self.coefficient == 'gate':
            return probabilities @ self.B
        return self.B.expand(*probabilities.shape[:-1], -1)

    def _relation_bias(self, ctx, log_gate, probabilities):
        beta = self.coefficients(probabilities).transpose(1, 2)
        return beta.unsqueeze(-1) * self.relation(ctx, probabilities).unsqueeze(1)

    def _predict(self, ctx, features):
        log_gate = self._log_gate(ctx, features)
        probabilities = log_gate.exp()
        q_gain, k_gain = (1 + probabilities @ (self._gains() - 1)).chunk(2, dim=-1)
        q = self._rotary(self._heads(self._query(ctx.F, ctx.G, q_gain)))
        k = self._rotary(self._heads(self._key(ctx.G, k_gain)))
        bias = self._relation_bias(ctx, log_gate, probabilities)
        positions = torch.arange(ctx.tokens.shape[1], device=q.device)
        mask = bias.masked_fill(positions[None, :] > positions[:, None], -torch.inf)
        attended = F.scaled_dot_product_attention(q, k, self._value(ctx), attn_mask=mask)
        return dict(logits=self._finish(ctx.skip, attended).unsqueeze(-2), log_gate=log_gate)


COMBINES = ('pre', 'post')
ADMISSIONS = ('full', 'half', 'global', 'query', 'head')
V13_VIEWS = (*VIEWS, 'prefix+scores+match', 'prefix+prediction+match')


class V13(V10):
    """Admit the V10 correction by query or head before a single value read."""

    def __init__(self, base, feature_dim, *, link, offset, coefficient, combine, admission, seed=1, p0=.55):
        assert combine in COMBINES and admission in ADMISSIONS
        super().__init__(base, feature_dim, link=link, offset=offset, coefficient=coefficient, seed=seed, p0=p0)
        self.combine, self.admission = combine, admission
        self.admission_logit = None
        self.admission_gate = None
        if admission == 'global':
            self.admission_logit = nn.Parameter(self.delta.new_zeros(()))
        elif admission in ('query', 'head'):
            outputs = 1 if admission == 'query' else base.heads
            self.admission_gate = _zero_linear(feature_dim, outputs, self.delta, seed)

    def optimizer_groups(self):
        groups = super().optimizer_groups()
        gate, = (group for group in groups if group['name'] == 'gate')
        if self.admission_logit is not None:
            gate['params'].append(self.admission_logit)
        elif self.admission_gate is not None:
            gate['params'].extend(self.admission_gate.parameters())
        return groups

    def admission_alpha(self, features):
        """Broadcast the admission dose to [batch, head, query, 1]."""
        shape = (features.shape[0], self.model.heads, features.shape[1], 1)
        if self.admission_gate is not None:
            alpha = self.admission_gate(features).sigmoid().transpose(1, 2).unsqueeze(-1)
        elif self.admission_logit is not None:
            alpha = self.admission_logit.sigmoid()
        else:
            alpha = features.new_tensor(1. if self.admission == 'full' else .5)
        return alpha.expand(shape)

    def _combine_attention(self, public, candidate, alpha, future):
        if self.combine == 'pre':
            # Interpolate finite scores before masking to avoid subtracting infinities.
            scores = public + alpha * (candidate - public)
            return scores.masked_fill(future, -torch.inf).softmax(-1)
        a0 = public.masked_fill(future, -torch.inf).softmax(-1)
        a = candidate.masked_fill(future, -torch.inf).softmax(-1)
        return a0 + alpha * (a - a0)

    def _predict(self, ctx, features):
        log_gate = self._log_gate(ctx, features)
        probabilities = log_gate.exp()
        q_gain, k_gain = (1 + probabilities @ (self._gains() - 1)).chunk(2, dim=-1)
        projected_q = self._query(ctx.F, ctx.G)
        projected_k = self._key(ctx.G)
        q0 = self._rotary(self._heads(projected_q))
        k0 = self._rotary(self._heads(projected_k))
        q = self._rotary(self._heads(projected_q * q_gain))
        k = self._rotary(self._heads(projected_k * k_gain))
        scale = self.model.head_dim ** -.5
        public = (q0 @ k0.transpose(-1, -2)) * scale
        beta = self.coefficients(probabilities).transpose(1, 2).unsqueeze(-1)
        candidate = (q @ k.transpose(-1, -2)) * scale + beta * self.relation(ctx, probabilities).unsqueeze(1)
        positions = torch.arange(ctx.tokens.shape[1], device=q.device)
        future = positions[None, :] > positions[:, None]
        attention = self._combine_attention(public, candidate, self.admission_alpha(features), future)
        # The branches are attention weights, not independent predictions. Read shared V and finish once.
        logits = self._finish(ctx.skip, attention @ self._value(ctx))
        return dict(logits=logits.unsqueeze(-2), log_gate=log_gate)


BINDINGS = ('query', 'both', 'norm', 'source', 'self', 'lag', 'content', 'sum')


class V14(V10):
    """Bind the predecessor relation's bias coefficients to each query–key pair."""

    def __init__(self, base, feature_dim, *, binding, seed=1, p0=.55):
        assert binding in BINDINGS
        super().__init__(base, feature_dim, link='context', offset=1, coefficient='gate', seed=seed, p0=p0)
        self.binding = binding
        log_private = math.log1p(-p0) - math.log(ROUTES - 1)
        log_prior = self.B.new_tensor((math.log(p0), *((log_private,) * (ROUTES - 1))))
        self.register_buffer('log_prior', log_prior, persistent=False)

    def pair_weights(self, log_gate):
        """Return route coefficients in [batch, query, key, route] order."""
        batch, length, routes = log_gate.shape
        shape = (batch, length, length, routes)
        query = log_gate.unsqueeze(2)
        if self.binding == 'query':
            return query.exp().expand(shape)
        if self.binding == 'self':
            return (query + query - self.log_prior).exp().expand(shape)

        source = log_gate
        if self.binding != 'content':
            shift = 2 if self.binding == 'lag' else 1
            missing = self.log_prior.expand(batch, shift, routes)
            source = torch.cat((missing, source), dim=1)[:, :length]
        source = source.unsqueeze(1)
        if self.binding == 'source':
            return source.exp().expand(shape)
        if self.binding == 'sum':
            return .5 * (query.exp() + source.exp())
        joint = query + source - self.log_prior
        return joint.softmax(dim=-1) if self.binding == 'norm' else joint.exp()

    def _relation_bias(self, ctx, log_gate, probabilities):
        beta = (self.pair_weights(log_gate) @ self.B).permute(0, 3, 1, 2)
        return beta * self.relation(ctx, probabilities).unsqueeze(1)


ENERGY_COMPATIBILITIES = ('relative', 'current', 'past', 'permuted', 'separate', 'previous')
COMPATIBILITIES = ('off', *ENERGY_COMPATIBILITIES, 'context_square')
QUERY_POWERS = (1, 2)


class V15(V10):
    """Add frozen token compatibility to the causal attention score."""

    def __init__(self, base, feature_dim, *, compatibility, query_power, seed=1, p0=.55):
        assert compatibility in COMPATIBILITIES
        assert type(query_power) is int and query_power in QUERY_POWERS
        super().__init__(base, feature_dim, link='context', offset=1, coefficient='gate', seed=seed, p0=p0)
        self.compatibility = compatibility
        self.query_power = query_power
        self.D = None if compatibility == 'off' else nn.Parameter(torch.zeros_like(self.B))
        if query_power == 2:
            log_private = math.log1p(-p0) - math.log(ROUTES - 1)
            log_prior = self.B.new_tensor((math.log(p0), *((log_private,) * (ROUTES - 1))))
            self.register_buffer('log_prior', log_prior, persistent=False)

    def optimizer_groups(self):
        groups = super().optimizer_groups()
        if self.D is not None:
            gain, = (group for group in groups if group['name'] == 'gain')
            gain['params'].append(self.D)
        return groups

    @torch.no_grad()
    def _token_energy(self, ctx):
        """Read only the vocabulary rows named by the visible input tokens."""
        model = self.model
        tokens = ctx.tokens
        if self.compatibility == 'permuted':
            tokens = (tokens + model.vocab // 2) % model.vocab
        elif self.compatibility == 'previous':
            tokens = tokens[:, :-1]
        readout = F.normalize(model.lm_head.weight[tokens], dim=-1)
        if self.compatibility == 'previous':
            # Column j receives the readout for token j-1. Column zero has no predecessor.
            readout = F.pad(readout, (0, 0, 1, 0))
        query = F.normalize(model.final_norm(ctx.skip), dim=-1)
        return math.sqrt(model.dim) * (query @ readout.transpose(-1, -2))

    def _compatibility_relation(self, ctx, relation):
        if self.compatibility == 'context_square':
            return relation.square()
        energy = self._token_energy(ctx)
        current = energy[..., 1:]
        # The first superdiagonal is E[j-1, j] for every evidence column j >= 1.
        past = energy.diagonal(offset=1, dim1=-2, dim2=-1).unsqueeze(-2)
        if self.compatibility == 'past':
            signal = past
        elif self.compatibility == 'current':
            signal = current
        else:
            signal = current - past
        if self.compatibility != 'separate':
            signal = relation[..., 1:] * signal
        return F.pad(signal, (1, 0))

    def _relation_bias(self, ctx, log_gate, probabilities):
        weights = probabilities if self.query_power == 1 else (log_gate + log_gate - self.log_prior).exp()
        relation = self.relation(ctx, probabilities)
        bias = self.coefficients(weights).transpose(1, 2).unsqueeze(-1) * relation.unsqueeze(1)
        if self.D is not None:
            beta = (weights @ self.D).transpose(1, 2).unsqueeze(-1)
            bias = bias + beta * self._compatibility_relation(ctx, relation).unsqueeze(1)
        return bias


class V17(V15):
    """Add an independently weighted cue and token contrast to the V15 score."""

    CONTRASTS = ('complement', 'duplicate', 'curve', 'current', 'past', 'wrong', 'plain', 'constant')

    def __init__(self, base, feature_dim, *, compatibility, query_power, contrast, seed=1, p0=.55):
        assert (compatibility, query_power) == ('relative', 2)
        assert contrast in self.CONTRASTS
        super().__init__(base, feature_dim, compatibility=compatibility, query_power=query_power, seed=seed, p0=p0)
        self.contrast = contrast
        self.C = nn.Parameter(torch.zeros_like(self.B))

    def optimizer_groups(self):
        groups = super().optimizer_groups()
        gain, = (group for group in groups if group['name'] == 'gain')
        gain['params'].append(self.C)
        return groups

    @torch.no_grad()
    def _wrong_energy(self, ctx):
        model = self.model
        tokens = (ctx.tokens + model.vocab // 2) % model.vocab
        readout = F.normalize(model.lm_head.weight[tokens], dim=-1)
        query = F.normalize(model.final_norm(ctx.skip), dim=-1)
        return math.sqrt(model.dim) * (query @ readout.transpose(-1, -2))

    def _relation_bias(self, ctx, log_gate, probabilities):
        weights = (log_gate + log_gate - self.log_prior).exp()
        relation = self.relation(ctx, probabilities)
        anchored = relation[..., 1:]
        energy = self._token_energy(ctx)
        current = energy[..., 1:]
        past = energy.diagonal(offset=1, dim1=-2, dim2=-1).unsqueeze(-2)
        delta = current - past
        bound = anchored * delta
        beta = self.coefficients(weights).transpose(1, 2).unsqueeze(-1)
        gamma = (weights @ self.D).transpose(1, 2).unsqueeze(-1)
        bias = beta * relation.unsqueeze(1) + gamma * F.pad(bound, (1, 0)).unsqueeze(1)

        if self.contrast == 'duplicate':
            extra = bound
        elif self.contrast == 'plain':
            extra = delta
        else:
            signal = delta
            if self.contrast == 'curve':
                signal = anchored
            elif self.contrast == 'current':
                signal = current
            elif self.contrast == 'past':
                signal = past
            elif self.contrast == 'wrong':
                wrong = self._wrong_energy(ctx)
                signal = wrong[..., 1:] - wrong.diagonal(offset=1, dim1=-2, dim2=-1).unsqueeze(-2)
            extra = (1 - anchored) * signal
        if self.contrast == 'constant':
            coefficient = self.C.mean(dim=0)[None, :, None, None]
        else:
            coefficient = (weights @ self.C).transpose(1, 2).unsqueeze(-1)
        return bias + coefficient * F.pad(extra, (1, 0)).unsqueeze(1)


PAIR_ADMISSIONS = ('admit', 'admit_change')
PAIR_SELECTIONS = ('select', 'select_flat', 'select_wrong', 'select_all')
PAIR_ROUTES = ('match', 'lag', 'word', 'constant', 'change', 'past', 'wrong', *PAIR_ADMISSIONS)


def _rotate_prefix_ownership(ownership):
    """Roll keys 1 through t right by one independently for each query t."""
    positions = torch.arange(ownership.shape[-1], device=ownership.device)
    query, key = positions[:, None], positions[None, :]
    source = torch.where(key == 1, query, (key - 1).clamp_min(0))
    rotated = ownership.gather(-1, source.expand_as(ownership))
    return rotated.masked_fill((key == 0) | (key > query), 0.)


def _redistribute_attention(parent, child_log, ownership, route):
    """Keep the unowned parent component and redistribute its owned mass."""
    child = child_log.exp()
    if route == 'select_all':
        return child
    if route == 'select_wrong':
        ownership = _rotate_prefix_ownership(ownership)
    mass = (parent * ownership).sum(dim=-1, keepdim=True)
    if route == 'select_flat':
        return (1 - mass) * parent + mass * child

    supported = ownership > 0
    has_mass = (child * ownership).sum(dim=-1, keepdim=True) > 0
    # Normalize the child conditional in log space. Empty rows use finite
    # intermediate values before selecting the unchanged parent distribution.
    log_ownership = ownership.masked_fill(~supported, 1.).log()
    owned_child = (child_log + log_ownership).masked_fill(~supported, -torch.inf)
    owned_child = owned_child.masked_fill(~has_mass, 0.)
    conditional = (owned_child - owned_child.logsumexp(dim=-1, keepdim=True)).exp()
    attention = parent * (1 - ownership) + mass * conditional
    return torch.where(has_mass, attention, parent)


class V18(V15):
    """Condition the mixture or the strength of the V15 evidence correction."""

    def __init__(self, base, feature_dim, *, compatibility, query_power, pair_route, seed=1, p0=.55):
        assert compatibility == 'relative' and type(query_power) is int and query_power == 2
        assert pair_route in PAIR_ROUTES + PAIR_SELECTIONS
        super().__init__(base, feature_dim, compatibility=compatibility, query_power=query_power, seed=seed, p0=p0)
        self.pair_route = pair_route
        self.theta = nn.Parameter(self.B.new_zeros(ROUTES))

    def optimizer_groups(self):
        groups = super().optimizer_groups()
        gate, = (group for group in groups if group['name'] == 'gate')
        gate['params'].append(self.theta)
        return groups

    def _pair_signal(self, tokens, relation, delta, past):
        route = self.pair_route
        if route in ('match', 'admit'):
            return 4 * relation
        if route == 'lag':
            return 4 * F.pad(relation[..., :-1], (1, 0))
        if route == 'word':
            matches = tokens.unsqueeze(-1) == tokens[:, None, :-1]
            return F.pad(matches.to(relation), (1, 0))
        if route == 'constant':
            return torch.ones_like(relation)
        if route == 'past':
            return F.pad(past, (1, 0))
        if route == 'wrong':
            return 4 * F.pad(relation[:, :-1, :], (0, 0, 1, 0))
        return delta

    def _pair_coefficients(self, qlog, signal):
        weights = qlog.exp()
        if self.pair_route in PAIR_ADMISSIONS:
            query_weights = qlog.softmax(dim=-1).flatten(0, 1)
            slope = torch.mm(query_weights, self.theta[:, None]).squeeze(-1).reshape(qlog.shape[:2])
            scale = 1 + (signal * slope.unsqueeze(-1)).tanh()
            return weights.unsqueeze(2) * scale.unsqueeze(-1)
        logits = qlog.unsqueeze(2) + signal.unsqueeze(-1) * self.theta
        return logits.softmax(dim=-1) * weights.sum(dim=-1)[:, :, None, None]

    def _relation_bias(self, ctx, log_gate, probabilities):
        relation = self.relation(ctx, probabilities)
        energy = self._token_energy(ctx)
        past = energy.diagonal(offset=1, dim1=-2, dim2=-1).unsqueeze(-2)
        delta = F.pad(energy[..., 1:] - past, (1, 0))
        signal = self._pair_signal(ctx.tokens, relation, delta, past)
        alpha = self._pair_coefficients(log_gate + log_gate - self.log_prior, signal)
        bias = relation.unsqueeze(-1) * ((alpha @ self.B) + (alpha @ self.D) * delta.unsqueeze(-1))
        return bias.permute(0, 3, 1, 2)

    def _selection_biases(self, ctx, log_gate, probabilities):
        relation = self.relation(ctx, probabilities)
        energy = self._token_energy(ctx)
        past = energy.diagonal(offset=1, dim1=-2, dim2=-1).unsqueeze(-2)
        delta = energy[..., 1:] - past
        qlog = log_gate + log_gate - self.log_prior
        weights = qlog.exp()
        # Match the operation order of the V15 relative compatibility bias.
        beta = self.coefficients(weights).transpose(1, 2).unsqueeze(-1)
        gamma = (weights @ self.D).transpose(1, 2).unsqueeze(-1)
        bound = F.pad(relation[..., 1:] * delta, (1, 0))
        parent = beta * relation.unsqueeze(1) + gamma * bound.unsqueeze(1)
        # Use the V18 past signal for every redistribution control.
        alpha = self._pair_coefficients(qlog, F.pad(past, (1, 0)))
        child = relation.unsqueeze(-1) * ((alpha @ self.B) + (alpha @ self.D) * F.pad(delta, (1, 0)).unsqueeze(-1))
        return parent, child.permute(0, 3, 1, 2), relation

    def _predict(self, ctx, features):
        if self.pair_route not in PAIR_SELECTIONS:
            return super()._predict(ctx, features)
        log_gate = self._log_gate(ctx, features)
        probabilities = log_gate.exp()
        q_gain, k_gain = (1 + probabilities @ (self._gains() - 1)).chunk(2, dim=-1)
        q = self._rotary(self._heads(self._query(ctx.F, ctx.G, q_gain)))
        k = self._rotary(self._heads(self._key(ctx.G, k_gain)))
        scores = (q @ k.transpose(-1, -2)) * (self.model.head_dim ** -.5)
        parent_bias, child_bias, relation = self._selection_biases(ctx, log_gate, probabilities)
        positions = torch.arange(scores.shape[-1], device=scores.device)
        future = positions[None, :] > positions[:, None]
        parent = (scores + parent_bias).masked_fill(future, -torch.inf).softmax(dim=-1)
        child_log = (scores + child_bias).masked_fill(future, -torch.inf).log_softmax(dim=-1)
        ownership = relation.clamp(0., 1.).square().masked_fill(future, 0.).unsqueeze(1)
        attention = _redistribute_attention(parent, child_log, ownership, self.pair_route)
        logits = self._finish(ctx.skip, attention @ self._value(ctx))
        return dict(logits=logits.unsqueeze(-2), log_gate=log_gate)


PARTITIONS = ('flat', 'old', 'old_soft', 'shuffle', 'shrink', 'shrink_grad')


class V16(V15):
    """Preserve public group mass or match the size of that attention change."""

    def __init__(self, base, feature_dim, *, compatibility, query_power, partition, seed=1, p0=.55):
        assert partition in PARTITIONS
        super().__init__(base, feature_dim, compatibility=compatibility, query_power=query_power, seed=seed, p0=p0)
        self.partition = partition
        if partition == 'shuffle':
            rng = torch.Generator(device='cpu').manual_seed(121716)
            offsets = torch.randint(base.experts, (base.vocab,), generator=rng, device='cpu')
            self.register_buffer('partition_offsets', offsets.to(self.delta.device), persistent=False)

    def _memberships(self, ctx):
        scores = ctx.scores.detach()
        if self.partition == 'old':
            return F.one_hot(scores.argmax(dim=-1), num_classes=scores.shape[-1]).to(scores)
        groups = scores.softmax(dim=-1)
        if self.partition == 'shuffle':
            columns = torch.arange(groups.shape[-1], device=groups.device)
            columns = (columns - self.partition_offsets[ctx.tokens].unsqueeze(-1)) % groups.shape[-1]
            groups = groups.gather(-1, columns)
        return groups

    @staticmethod
    def _nested_attention(public, private, groups):
        g = groups.unsqueeze(1)
        public_mass, private_mass = public @ g, private @ g
        keep = private_mass >= torch.finfo(private.dtype).tiny
        denominator = torch.where(keep, private_mass, 1.)
        detached = denominator.detach()
        # The unit factor carries the denominator derivative without squaring its reciprocal.
        inverse_gradient = (detached.log() - denominator.log()).exp()
        ratio = (public_mass.masked_fill(~keep, 0.) / detached) * inverse_gradient
        keys = g.transpose(-1, -2)
        # An underflowed group uses its public conditional. Empty groups contribute zero.
        fallback = (~keep).to(public.dtype) @ keys
        attention = private * (ratio @ keys) + public * fallback
        return attention / attention.sum(dim=-1, keepdim=True)

    def _partition_attention(self, ctx, public, private):
        if self.partition == 'flat':
            return private
        attention = self._nested_attention(public, private, self._memberships(ctx))
        if self.partition in ('shrink', 'shrink_grad'):
            delta = public - private
            distance = .5 * delta.abs().sum(dim=-1, keepdim=True)
            movement = .5 * (attention - private).abs().sum(dim=-1, keepdim=True)
            use = distance > 1e-6
            denominator = torch.where(use, distance, 1.)
            ratio = torch.where(use, movement / denominator, 0.).clamp(0., 1.)
            if self.partition == 'shrink':
                ratio = ratio.detach()
            return private + ratio * delta
        return attention

    def _attention_paths(self, ctx, log_gate):
        probabilities = log_gate.exp()
        q_gain, k_gain = (1 + probabilities @ (self._gains() - 1)).chunk(2, dim=-1)
        projected_q = self._query(ctx.F, ctx.G)
        projected_k = self._key(ctx.G)
        q0, k0 = (self._rotary(self._heads(x)) for x in (projected_q, projected_k))
        q1, k1 = (self._rotary(self._heads(x)) for x in (projected_q * q_gain, projected_k * k_gain))
        scale = self.model.head_dim ** -.5
        positions = torch.arange(ctx.tokens.shape[1], device=q0.device)
        future = positions[None, :] > positions[:, None]
        bias = self._relation_bias(ctx, log_gate, probabilities)
        public = (q0 @ k0.transpose(-1, -2)) * scale
        private = (q1 @ k1.transpose(-1, -2)) * scale + bias
        return tuple(scores.masked_fill(future, -torch.inf).softmax(dim=-1) for scores in (public, private))

    def _predict(self, ctx, features):
        log_gate = self._log_gate(ctx, features)
        public, private = self._attention_paths(ctx, log_gate)
        attention = self._partition_attention(ctx, public, private)
        logits = self._finish(ctx.skip, attention @ self._value(ctx))
        return dict(logits=logits.unsqueeze(-2), log_gate=log_gate)
