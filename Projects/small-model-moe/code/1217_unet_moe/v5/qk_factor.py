"""Signed two-factor query corrections over the frozen V5 rows backbone."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from qk_bridge import _shift_query, TABLE_WIDTH
import qk_data as data
import qk_role_evidence as evidence
import qk_rows
import qk_standard as standard


READS = ('direct', 'oracle', 'four', 'blend')
LEARNED = ('four', 'blend')
INITIALIZATIONS = {
    'direct': ('identity',),
    'oracle': ('identity', 'neutral'),
    'four': ('identity', 'cancel'),
    'blend': ('identity', 'cancel'),
}
TABLES = ('public_attention', 'cooccurrence', 'echo_one', 'frequency_echo', 'token_shuffle',
          'row_roll', 'random', 'role')
ROUTES, FACTORS, PUBLIC_CUT = 4, 2, .95


def anonymous_components(ids, embedding, lookup):
    ids = ids.sort(dim=-1).values
    values = F.embedding(ids, embedding)
    return lookup[ids].transpose(1, 2) @ values / 2


def answer_terms(logits, target, log_gate):
    """Return per-example NLL and, for independent reads, the answer posterior."""
    if logits.ndim == 2:
        return F.cross_entropy(logits.float(), target, reduction='none'), None
    answer = target[:, None, None].expand(-1, ROUTES, 1)
    joint = log_gate + logits.float().log_softmax(-1).gather(-1, answer).squeeze(-1)
    return -joint.logsumexp(-1), joint.detach().softmax(-1)


class Factor(nn.Module):
    def __init__(self, backbone, tables, lookup, arm, seed):
        super().__init__()
        assert isinstance(backbone, qk_rows.RowsPerLayer) and backbone.layout == 'rows'
        assert (backbone.depth, backbone.span, backbone.experts, backbone.topk, backbone.balance) == (3, 5, 4, 2, 'aux')
        assert not backbone.rotary and not backbone.lexical and backbone.first_window is None
        assert backbone.match == 'gg' and backbone.condition is None and backbone.coupling is None
        assert backbone.relation is None and backbone.scales is None
        assert all(layer.content_path == 'native' for layer in backbone.layers)
        self.backbone = deepcopy(backbone).requires_grad_(False).eval()
        self.read, self.site, self.guard, self.init = (arm[key] for key in ('read', 'site', 'guard', 'init'))
        assert self.init in INITIALIZATIONS[self.read]
        self.mode = 'oracle' if self.read == 'oracle' else 'standard'
        self.role = arm['table'] == 'role'
        weight = backbone.tok_emb.weight
        assert weight.dtype == torch.float32
        if not self.role:
            self.register_buffer('lookup', lookup.detach().to(weight, copy=True))
        if self.read != 'oracle':
            self.A, self.B = (nn.Parameter(table.detach().to(weight, copy=True)) for table in tables)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if self.read == 'direct':
                self.direct = nn.Linear(TABLE_WIDTH, FACTORS, device='cpu', dtype=torch.float32).to(weight)
                nn.init.zeros_(self.direct.weight)
                nn.init.zeros_(self.direct.bias)
            else:
                private = weight.new_full((ROUTES - 1, FACTORS), -1. if self.init == 'neutral' else 0.)
                if self.init == 'cancel':
                    noise = torch.randn(private.shape, device='cpu', dtype=torch.float32)
                    private.copy_(-1 + .07 * noise.to(weight))
                self.private = nn.Parameter(private)
                if self.read in LEARNED:
                    # Separate the gate seed from the specialist draw so init arms share a gate.
                    torch.random.default_generator.manual_seed(seed)
                    gate = nn.Linear(TABLE_WIDTH, ROUTES, device='cpu', dtype=torch.float32)
                    nn.init.normal_(gate.weight, mean=0., std=.01)
                    with torch.no_grad():
                        gate.bias.zero_()
                        gate.bias[0] = math.log(.55 / .45) + math.log(3)
                    self.gate = gate.to(weight)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def optimizer_groups(self):
        if self.read == 'oracle':
            return {'specialist': [self.private]}
        if self.read == 'direct':
            return {'specialist': list(self.direct.parameters()), 'router': [self.A, self.B]}
        return {'specialist': [self.private], 'router': [self.A, self.B, *self.gate.parameters()]}

    def condition(self, x):
        return self.A[x[:, 42] - 71] * self.B[x[:, 43] - 83]

    def gate_grid(self):
        with torch.autocast(self.A.device.type, enabled=False):
            return self.gate(self.A[:, None] * self.B[None]).log_softmax(-1)

    def coefficients(self):
        return torch.cat((torch.zeros_like(self.private[:1]), self.private), dim=0)

    def components(self, x):
        with torch.autocast(x.device.type, enabled=False):
            ids = evidence.query_ids(x)
            embedding = self.backbone.tok_emb.weight
            if self.role:
                return F.embedding(ids[:, :2], embedding) / 2
            return anonymous_components(ids, embedding, self.lookup)

    def _native(self, h, delta, trace):
        base = self.backbone
        for index, layer in enumerate(base.layers):
            source = _shift_query(h, delta) if self.site == 'all' or index == 0 else None
            if trace and index == base.depth - 1:
                context = dict(q_input=h if source is None else source, k_input=h)
            h = layer(h, base.topk, None, q_source=source)[0]
        logits = base.lm_head(base.final_norm(h[:, -1]))[:, standard.COLORS].float()
        attention = standard.position_attention(base, context) if trace else None
        return logits, attention

    def forward(self, x, group=None, *, training_read=False, trace=False):
        """Default to one deployed read. A rule tensor is accepted only by oracle."""
        assert (group is not None) == (self.read == 'oracle')
        base = self.backbone
        h = base.tok_emb(qk_rows.pack_rows(x, 'rows')) + base.pos_emb
        with torch.autocast(x.device.type, enabled=False):
            components = self.components(x)
            log_gate, route = None, None
            if self.read == 'direct':
                coeff = self.direct(self.condition(x))
            elif self.read == 'oracle':
                route = group
                coeff = self.coefficients()[route]
            else:
                log_gate = self.gate(self.condition(x)).log_softmax(-1)
                route = log_gate.argmax(-1)
                bank = self.coefficients()
                if training_read and self.read == 'four':
                    coeff = bank.unsqueeze(0).expand(len(x), -1, -1)
                elif training_read and self.read == 'blend':
                    coeff = log_gate.exp() @ bank
                else:
                    coeff = bank[route]
            if coeff.ndim == 3:
                delta = (coeff @ components).flatten(0, 1)
                h = h[:, None].expand(-1, ROUTES, -1, -1).flatten(0, 1)
            else:
                delta = (coeff.unsqueeze(1) @ components).squeeze(1)
        logits, attention = self._native(h, delta, trace)
        if coeff.ndim == 3:
            logits = logits.unflatten(0, (len(x), ROUTES))
            if trace:
                attention = attention.unflatten(0, (len(x), ROUTES))
        return logits, attention, log_gate, route

    def budget(self):
        base = self.backbone
        native = standard.budget(base)
        inactive = base.depth * (base.experts - base.topk) * 2 * base.dim * base.hidden
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        nominal = native['effective_parameters'] + trainable
        lookup = 0 if self.role else self.lookup.numel()
        shared = native['effective_parameters'] - inactive
        prompt = 0 if self.read == 'oracle' else 2 * TABLE_WIDTH
        gate = TABLE_WIDTH * ROUTES if self.read in LEARNED else 0
        direct = TABLE_WIDTH * FACTORS if self.read == 'direct' else 0
        factors = 0 if self.role else 4 * FACTORS * base.dim
        correction = FACTORS * base.dim
        fusion = ROUTES * FACTORS if self.read == 'blend' else 0
        paths = ROUTES if self.read == 'four' else 1
        active = shared + prompt + gate + int(self.read in LEARNED) * ROUTES
        active += direct + int(self.read == 'direct') * FACTORS
        hard_private = 0 if self.read == 'direct' else FACTORS
        train_private = (ROUTES - 1) * FACTORS if self.read in LEARNED else hard_private
        overhead = factors + gate + direct
        dense = native['forward_mac_per_example']
        full = native['dense_full_attention_mac_per_example']
        top2 = native['theoretical_top2_mac_per_example']
        return dict(effective_parameters=nominal, stored_parameters=nominal + lookup,
                    trainable_parameters=trainable, lookup_elements=lookup,
                    hard_public_active_parameters=active, hard_private_active_parameters=active + hard_private,
                    train_max_active_parameters=active + train_private,
                    hard_reads_per_example=1, train_reads_per_example=paths,
                    forward_mac_per_example=dense + overhead + correction,
                    train_forward_mac_per_example=paths * (dense + correction) + overhead + fusion,
                    hard_full_square_mac_per_example=full + overhead + correction,
                    train_full_square_mac_per_example=paths * (full + correction) + overhead + fusion,
                    hard_theoretical_top2_mac_per_example=top2 + overhead + correction,
                    train_theoretical_top2_mac_per_example=paths * (top2 + correction) + overhead + fusion,
                    prompt_scalar_multiplies_per_example=0 if self.read == 'oracle' else TABLE_WIDTH,
                    factor_scale_multiplies_per_example=FACTORS * base.dim)


def optimizer_for(model, arm):
    rates = {'specialist': arm['lr'], 'router': arm['router_lr']}
    groups = [dict(name=name, params=params, lr=rates[name]) for name, params in model.optimizer_groups().items()]
    return torch.optim.AdamW(groups, betas=(.9, .95), weight_decay=0., foreach=False)


def update(model, optimizer, x, target, group=None, *, bf16=True):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
        logits, _, log_gate, _ = model(x, group, training_read=True)
    losses, _ = answer_terms(logits, target, log_gate)
    visible_ce = losses.detach().mean()
    if model.guard:
        keep = log_gate.detach()[:, 0].exp() < PUBLIC_CUT
        admitted = int(keep.sum().item())
        objective = losses.masked_fill(~keep, 0.).mean()
    else:
        admitted = len(x)
        objective = losses.mean()
    norm = visible_ce.new_zeros(())
    if admitted:
        objective.backward()
        params = [p for entry in optimizer.param_groups for p in entry['params']]
        norm = nn.utils.clip_grad_norm_(params, 1., foreach=False)
        optimizer.step()
    return dict(ce=visible_ce, update_ce=objective.detach(), grad_norm=norm.detach(), admitted=admitted)


@torch.no_grad()
def evaluate(model, x, group=None, *, bf16=True):
    assert (group is not None) == (model.read == 'oracle')
    device = model.backbone.pos_emb.device
    logits, attention = [], []
    for offset in range(0, len(x), 192):
        part = slice(offset, offset + 192)
        rule = group[part].to(device) if group is not None else None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            z, mass, _, _ = model(x[part].to(device), rule, trace=True)
        logits.append(z.cpu())
        attention.append(mass.cpu())
    return torch.cat(logits), torch.cat(attention)
