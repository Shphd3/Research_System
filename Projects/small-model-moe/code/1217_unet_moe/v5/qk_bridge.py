"""Q4f query corrections on a warmed V5 rows-layout backbone.

Load the native checkpoint with qk_standard.make_model before wrapping it.
Pass the same prelearned A and B tensors to every arm. The bridge owns its
copies. Use optimizer_groups() for main-task rates and qk_standard.objective
for the color CE and native aux term. Trace attention is the [batch, 4]
final-layer evidence mass. Its softmax includes the query position itself.
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

import qk_role_evidence as evidence
import qk_rows
import qk_standard as standard


TABLE_WIDTH = 32
ROUTES = 4
COMPONENTS = 4
ANONYMOUS_GROUPS = {'groups2': 2, 'groups4': 4, 'random2': 2, 'random4': 4}
ANONYMOUS_MODES = ('scalar', 'bilinear', *ANONYMOUS_GROUPS, *evidence.FEATURES)
TRAINED_GATE_MODES = ('route', 'groups2', 'groups4', *evidence.GATES)


def validate_adapter(mode, site, channels, *, train_base=False):
    assert site in ('query', 'input', 'first')
    if mode in evidence.FEATURES:
        assert site == 'query' and channels == 'anonymous' and not train_base
    if channels == 'anonymous':
        assert mode in ANONYMOUS_MODES
    else:
        assert channels in ('role', 'vector', 'offset', 'state') and mode in ('direct', 'route')


def _shift_query(h, delta):
    source = h.clone()
    source[:, -1] = h[:, -1] + delta
    return source


class Bridge(nn.Module):
    """Add a prefix-conditioned correction before native query normalization."""

    balance = 'aux'
    mode = 'standard'

    def __init__(self, backbone, A, B, mode, site='query', channels='role', seed=0,
                 train_base=False, train_tables=True):
        super().__init__()
        validate_adapter(mode, site, channels, train_base=train_base)
        assert isinstance(backbone, qk_rows.RowsPerLayer) and backbone.layout == 'rows'
        assert backbone.depth == 3 and backbone.balance == self.balance
        assert backbone.experts == 4 and backbone.topk == 2
        assert not backbone.rotary and not backbone.lexical and backbone.first_window is None
        assert backbone.match == 'gg' and backbone.condition is None
        assert backbone.relation is None and backbone.scales is None
        self.backbone = deepcopy(backbone).requires_grad_(train_base)
        self.adapter_mode, self.site, self.channels = mode, site, channels
        dim = backbone.dim
        self.component_groups = ANONYMOUS_GROUPS.get(mode, 0)
        if mode in evidence.FEATURES:
            width = 3
        elif channels == 'anonymous':
            width = 1 if mode == 'scalar' else dim if mode == 'bilinear' else self.component_groups
        else:
            width = {'role': 2, 'vector': 2 * dim, 'state': dim, 'offset': dim}[channels]
        weight = self.backbone.tok_emb.weight
        self.A = nn.Parameter(A.detach().to(weight, copy=True), requires_grad=train_tables)
        self.B = nn.Parameter(B.detach().to(weight, copy=True), requires_grad=train_tables)
        if mode in evidence.FEATURES:
            self.register_buffer('role_features', weight.new_zeros(backbone.vocab, 3))

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if mode != 'route':
                self.adapter = nn.Linear(TABLE_WIDTH, width, bias=True, device='cpu', dtype=weight.dtype)
                nn.init.zeros_(self.adapter.weight)
                nn.init.zeros_(self.adapter.bias)
                self.adapter.to(weight)
            else:
                self.gate = nn.Linear(TABLE_WIDTH, ROUTES, bias=True, device='cpu', dtype=weight.dtype)
                nn.init.normal_(self.gate.weight, std=1 / math.sqrt(TABLE_WIDTH))
                nn.init.zeros_(self.gate.bias)
                self.gate.to(weight)
                self.adapter = nn.Parameter(weight.new_zeros(ROUTES, width))
            if self.component_groups:
                self.gate = nn.Linear(dim, self.component_groups + 1, bias=True, device='cpu', dtype=weight.dtype)
                nn.init.normal_(self.gate.weight, std=1 / math.sqrt(dim))
                nn.init.zeros_(self.gate.bias)
                self.gate.to(weight).requires_grad_(mode in TRAINED_GATE_MODES)
            if mode in evidence.GATES:
                self.gate = nn.Linear(3, 3, bias=False, device='cpu', dtype=weight.dtype)
                nn.init.normal_(self.gate.weight, std=1 / math.sqrt(3))
                self.gate.to(weight)

    def _condition(self, x):
        return self.A[x[:, 42] - 71] * self.B[x[:, 43] - 83]

    def _effect(self, x):
        z = self._condition(x)
        if self.adapter_mode == 'direct':
            return self.adapter(z), None
        probabilities = self.gate(z).softmax(-1)
        return probabilities @ self.adapter, probabilities

    def _delta(self, x, h0, effect):
        if self.channels == 'state':
            return effect * h0[:, -1]
        if self.channels == 'offset':
            return effect * qk_rows.EMBED_STD
        role_ids = torch.stack((x[:, 40], x[:, 37]), dim=1)
        alias, item = F.embedding(role_ids, self.backbone.tok_emb.weight).unbind(1)
        u, v = effect.chunk(2, dim=-1)
        return (u * alias + v * item) / 2

    def _anonymous_components(self, embeddings, effect):
        """Apply one shared coefficient rule to all token embeddings.

        Probabilities include the final null column. Only non-null groups
        contribute to the signed coefficient of a component.
        """
        probabilities = None
        if self.adapter_mode == 'scalar':
            coefficients = effect.expand(-1, COMPONENTS)
        elif self.adapter_mode == 'bilinear':
            scale = qk_rows.EMBED_STD * math.sqrt(self.backbone.dim)
            coefficients = (embeddings * effect.unsqueeze(1)).sum(dim=-1) / scale
        else:
            probabilities = self.gate(embeddings / qk_rows.EMBED_STD).softmax(dim=-1)
            coefficients = (probabilities[..., :-1] @ effect.unsqueeze(-1)).squeeze(-1)
        delta = (coefficients.unsqueeze(-1) * embeddings).sum(dim=1) / 2
        return delta, coefficients, probabilities

    def _evidence_components(self, ids, embeddings, effect):
        features = self.role_features[ids]
        probabilities = None
        if self.adapter_mode in evidence.GATES:
            probabilities = self.gate(features).softmax(-1)
            features = probabilities
        coefficients = (features @ effect.unsqueeze(-1)).squeeze(-1)
        delta = (coefficients.unsqueeze(-1) * embeddings).sum(dim=1) / 2
        return delta, coefficients, probabilities

    def forward(self, x, last=False, trace=False):
        base = self.backbone
        packed = qk_rows.pack_rows(x, 'rows')
        h0 = base.tok_emb(packed) + base.pos_emb[:5].unsqueeze(0)
        if self.channels == 'anonymous':
            ids = evidence.query_ids(x)
            embeddings = F.embedding(ids, base.tok_emb.weight)
            effect = self.adapter(self._condition(x))
            if self.adapter_mode in evidence.FEATURES:
                delta, coefficients, probabilities = self._evidence_components(ids, embeddings, effect)
            else:
                delta, coefficients, probabilities = self._anonymous_components(embeddings, effect)
        else:
            effect, probabilities = self._effect(x)
            delta = self._delta(x, h0, effect)
        h = _shift_query(h0, delta) if self.site == 'input' else h0
        aux, loads = [], []
        if trace:
            weights, scores, values = [], [], []
        for index, layer in enumerate(base.layers):
            correct_q = self.site == 'query' or (self.site == 'first' and index == 0)
            q_source = _shift_query(h, delta) if correct_q else None
            if trace and index == base.depth - 1:
                context = h
                q_input = h if q_source is None else q_source
            h, layer_aux, layer_loads, layer_weights, layer_scores, layer_values = layer(
                h, base.topk, None, q_source=q_source,
            )
            aux.append(layer_aux)
            loads.append(layer_loads)
            if trace:
                if index == 0:
                    fine = h
                weights.append(layer_weights)
                scores.append(layer_scores)
                values.append(layer_values)

        logits = base.lm_head(base.final_norm(h[:, -1, :] if last else h))
        out = dict(logits=logits, aux=torch.stack(aux).mean(), loads=torch.stack(loads))
        if trace:
            out.update(weights=torch.stack(weights, dim=2), scores=torch.stack(scores, dim=2),
                       values=torch.stack(values, dim=2), fine=fine, context=context,
                       q_input=q_input, k_input=context, effect=effect, route_probs=probabilities)
            if self.channels == 'anonymous':
                out['component_coefficients'] = coefficients
            out['attention'] = standard.position_attention(base, out)
        return out

    def optimizer_groups(self):
        """Trainable parameters by main-task LR group, in optimizer order."""
        groups = dict(base=list(self.backbone.parameters()), tables=[self.A, self.B])
        if self.adapter_mode == 'route':
            groups['adapter'] = [self.adapter]
        else:
            groups['adapter'] = list(self.adapter.parameters())
        if self.adapter_mode in TRAINED_GATE_MODES:
            groups['gate'] = list(self.gate.parameters())
        groups = {name: [p for p in params if p.requires_grad] for name, params in groups.items()}
        return {name: params for name, params in groups.items() if params}

    def budget(self):
        """Native MAC conventions with correction MACs and prompt lookups per example."""
        base = self.backbone
        budget = standard.budget(base)
        table_parameters = self.A.numel() + self.B.numel()
        if self.adapter_mode == 'route':
            adapter_mac = self.adapter.numel()
            gate_mac = self.gate.weight.numel()
        else:
            adapter_mac = self.adapter.weight.numel()
            gate_mac = 0
        if self.channels == 'anonymous':
            # Include the weighted embedding sum and any coefficient dot products.
            adapter_mac += COMPONENTS * base.dim
            if self.adapter_mode == 'bilinear':
                adapter_mac += COMPONENTS * base.dim
            if self.component_groups:
                adapter_mac += COMPONENTS * self.component_groups
                gate_mac = COMPONENTS * self.gate.weight.numel()
        if self.adapter_mode in evidence.FEATURES:
            adapter_mac += COMPONENTS * 3
            if self.adapter_mode in evidence.GATES:
                gate_mac = COMPONENTS * self.gate.weight.numel()
        total = sum(p.numel() for p in self.parameters())
        inactive = base.depth * (base.experts - base.topk) * 2 * base.dim * base.hidden
        for key in ('forward_mac_per_example', 'train_forward_mac_per_example',
                    'theoretical_top2_mac_per_example', 'theoretical_top2_full_attention_mac_per_example',
                    'dense_full_attention_mac_per_example'):
            budget[key] += adapter_mac + gate_mac
        budget.update(effective_parameters=total, stored_parameters=total,
                      trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
                      nominal_active_parameters=total - inactive, table_parameters=table_parameters,
                      table_lookups_per_example=2, adapter_mac_per_example=adapter_mac,
                      gate_mac_per_example=gate_mac)
        if self.adapter_mode in evidence.FEATURES:
            elements = self.role_features.numel()
            budget['stored_parameters'] += elements
            budget.update(role_feature_buffer_elements=elements, role_feature_lookups_per_example=COMPONENTS)
        return budget
