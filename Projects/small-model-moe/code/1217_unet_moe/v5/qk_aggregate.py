"""Q15 aggregation controls over the Q12c public match and private gains."""
import math

import torch
from torch import nn
from torch.nn import functional as F

import qk_gain as gain
import qk_latent as latent


SPEC = dict(scale=0., jitter=.07, p0=.55, split=False, read='hard', credit='soft')
RATES = dict(lr_q=(0., .03, .03, .03), lr_c=.036, lr_v=.004)
READS = ('hard', 'pick0', 'channels', 'scores', 'attention', 'probability', 'uniform')
PARTS = ('q', 'k', 'qk', 'none')
VALUE_PATHS = ('shared', 'frozen', 'split')
ONE_SIDE_WRITES = ('guard', 'offset', 'gain_only')
FACTORIAL_WRITES = ('postpost', 'priorpost', 'postexpect', 'priorexpect')
WRITES = ('all', 'private', 'both', 'rotated', 'mass', *ONE_SIDE_WRITES, *FACTORIAL_WRITES, 'gateonly')
PUBLIC_WRITE_CUT = .95
WRITE_ROLL = 17
EXPERT_WRITE_MASS = .5
CYCLE = (0, 2, 3, 1)
INVERSE_CYCLE = (0, 3, 1, 2)
W_INITIALIZATIONS = ('wbase', 'wperm', 'wtop4', 'wtop4perm', 'wdrop4', 'wsign', 'wblank')
W_SEED_OFFSET = 2_200_119
MATCH_MAC = 32 * 24 + 4 * 24


class FreeMatch(gain.Gain):
    """Add a full matrix to each private matcher in the original coordinates."""

    def __init__(self, warmed, seed, parts, free_lr):
        super().__init__(warmed, SPEC, seed, mode='gain')
        assert parts in ('q', 'k') and math.isfinite(free_lr) and free_lr > 0
        self.parts, self.free_lr = parts, free_lr
        self.D = nn.Parameter(self.W.new_zeros((latent.ROUTES - 1, *self.W.shape)))

    def budget(self):
        counts = super().budget()
        dense = self.D.numel()
        gain_slots = getattr(self, self.parts.upper())[1:].numel()
        frozen_slots = gain_slots if self.blank_match else 0
        active_gains = gain_slots - frozen_slots
        counts['condition_parameters'] -= dense
        counts['stored_parameters'] += self.Wprivate.numel()
        counts['qk_effective'] += dense
        counts['qk_stored'] += dense + self.Wprivate.numel()
        counts['trainable_parameters'] = active_gains + dense + counts['condition_parameters'] + self.V.numel()
        counts['qk_trainable_parameters'] = active_gains + dense
        counts['route_mac_per_example'] += MATCH_MAC
        counts['forward_mac_per_example'] += MATCH_MAC
        counts['train_forward_mac_per_example'] += latent.ROUTES * MATCH_MAC
        counts.update(d_trainable_parameters=dense, d_adam_groups=latent.ROUTES - 1,
                      nonfunctional_private_gain_slots=frozen_slots, d_mac_per_route=MATCH_MAC)
        return counts


@torch.no_grad()
def install_private_match(model, init, parts, seed):
    """Freeze a private matcher and start its active private gains at zero."""
    assert init in W_INITIALIZATIONS and parts in ('q', 'k')
    seed += W_SEED_OFFSET
    rng = torch.Generator(device='cpu').manual_seed(seed)
    W = model.W
    private = W.clone()
    norm = W.double().norm()
    energy_fraction = 1.
    if isinstance(model, FreeMatch):
        assert parts == model.parts
        model.blank_match = init == 'wblank'
    if init == 'wblank':
        assert isinstance(model, FreeMatch)
        private.zero_()
        energy_fraction = 0.
    if init in ('wtop4', 'wtop4perm', 'wdrop4'):
        left, singular, right = torch.linalg.svd(W.double(), full_matrices=False)
        directions = slice(4, None) if init == 'wdrop4' else slice(None, 4)
        kept = singular[directions]
        energy_fraction = float(kept.square().sum() / singular.square().sum())
        private = (left[:, directions] * kept) @ right[directions]
        retained_norm = private.norm()
        assert retained_norm > 0
        private = (private * (norm / retained_norm)).to(W)
    if init in ('wperm', 'wtop4perm'):
        rows, columns = (torch.randperm(size, generator=rng, device='cpu').to(W.device) for size in W.shape)
        private = private.index_select(0, rows).index_select(1, columns)
    elif init == 'wsign':
        size = W.shape[0 if parts == 'q' else 1]
        signs = (2 * torch.randint(2, (size,), generator=rng, device='cpu') - 1).to(W)
        private = W * (signs[:, None] if parts == 'q' else signs)
    model.register_buffer('Wprivate', private)
    getattr(model, parts.upper())[1:].zero_()
    return dict(w_seed=seed, w_public_norm=float(norm), w_private_norm=float(private.double().norm()),
                w_energy_fraction_kept=energy_fraction, w_extra_stored_elements=private.numel())


class SplitValue(gain.Gain):
    """Four value routes around warm V. The public residual is fixed zero."""

    def __init__(self, warmed, spec, seed):
        super().__init__(warmed, spec, seed, mode='gain')
        warm_value = self.V.detach()
        del self.V
        self.register_buffer('V', warm_value)
        self.private_value = nn.Parameter(warm_value.new_zeros((latent.ROUTES - 1, *warm_value.shape)))

    def budget(self):
        counts = super().budget()
        fixed, private = self.V.numel(), self.private_value.numel()
        counts['stored_parameters'] += fixed
        counts['effective_parameters'] += fixed
        counts['condition_parameters'] += fixed - private
        counts.update(value_parameters=fixed + private, frozen_value_parameters=fixed,
                      private_value_parameters=private, private_value_adam_groups=latent.ROUTES - 1)
        return counts


class AdamState(latent.AdamState):
    """Use the native route clocks for the enabled Q/K components of one arm.

    The training parts are fixed for this state. An omitted component keeps
    its weights and moments. Split V has separate clocks for its private banks.
    """

    def __init__(self, model, *, parts='qk'):
        assert parts in PARTS
        super().__init__(model)
        self.parts = parts
        if isinstance(model, SplitValue):
            self.register_buffer('private_value_m', torch.zeros_like(model.private_value))
            self.register_buffer('private_value_v', torch.zeros_like(model.private_value))
            self.register_buffer('private_value_steps', torch.zeros_like(self.qk_steps[1:]))
        if isinstance(model, FreeMatch):
            self.register_buffer('D_m', torch.zeros_like(model.D))
            self.register_buffer('D_v', torch.zeros_like(model.D))
            self.register_buffer('D_steps', torch.zeros_like(self.qk_steps[1:]))


def fork(warmed, seed, *, prior_tables=None, parts='qk', value='shared', free_lr=0.):
    """Fork from warm weights using the Gain constructor seed.

    Supply the original Q12c prior A/B tables for its exact conditioned fork.
    Initialize the split value banks after the same seeded Q/K and gate draws.
    """
    assert value in VALUE_PATHS
    if free_lr != 0:
        assert value == 'shared'
        model = FreeMatch(warmed, seed, parts, free_lr)
    else:
        model = (SplitValue(warmed, SPEC, seed) if value == 'split'
                 else gain.Gain(warmed, SPEC, seed, mode='gain'))
    if prior_tables is not None:
        with torch.no_grad():
            model.A.copy_(prior_tables[0])
            model.B.copy_(prior_tables[1])
    return model, AdamState(model, parts=parts)


def deployment_read(read):
    """Return the primary deployment read for a training objective."""
    return 'hard' if read in ('probability', 'expected') else read


def _value_logits(model, x, values, attention, branches):
    # Attention is [batch, paths, records]. Shared V is gathered only once.
    values = values[:, None]
    if isinstance(model, SplitValue):
        colors = x[:, 7:32:8] - 55
        private = model.private_value
        residual = torch.cat((torch.zeros_like(private[:1]), private), dim=0)
        values = values + residual[branches[..., None], colors[:, None, :]]
    return (attention.unsqueeze(-2) @ values).squeeze(-2)


def _branch_scores(model, f, keys, q, k, branches):
    if not hasattr(model, 'Wprivate'):
        return model._scores(f, keys, q, k)
    matrices = torch.where((branches == 0)[..., None, None], model.W, model.Wprivate)
    query = ((f[:, None, :] * q).unsqueeze(-2) @ matrices).transpose(-1, -2)
    row_keys = keys[:, None, :, :] * k.unsqueeze(-2)
    scores = (row_keys @ query).squeeze(-1)
    if isinstance(model, FreeMatch):
        bank = torch.cat((torch.zeros_like(model.D[:1]), model.D), dim=0)
        correction = (f[:, None, None, :] @ bank[branches]).transpose(-1, -2)
        scores = scores + (keys[:, None] @ correction).squeeze(-1)
    return scores


def _read(model, x, read, parts, gate_action):
    """Return effective log weights, scores, attention, and any selected branch."""
    if hasattr(model, 'Wprivate'):
        assert read in ('hard', 'pick0', 'probability') and parts in ('q', 'k')
    log_gate, f, keys, values = latent._inputs(model, x, None)
    q = model.Q if parts in ('q', 'qk') else torch.ones_like(model.Q)
    k = model.K if parts in ('k', 'qk') else torch.ones_like(model.K)
    if read in ('hard', 'pick0'):
        pick = log_gate.argmax(-1) if read == 'hard' else x.new_zeros(len(x))
        if gate_action == 'cycle':
            pick = pick.new_tensor(CYCLE)[pick]
        branches = pick[:, None]
        scores = _branch_scores(model, f, keys, q[branches], k[branches], branches)
        attention = scores.softmax(-1)
        logits = _value_logits(model, x, values, attention, branches)
        return log_gate, logits.squeeze(1), attention.squeeze(1), pick

    if gate_action == 'cycle':
        log_gate = log_gate[:, INVERSE_CYCLE]
    if read == 'uniform':
        log_gate = torch.full_like(log_gate, -torch.log(log_gate.new_tensor(latent.ROUTES)))
    pi = log_gate.exp()
    if read == 'channels':
        q = (1 + pi @ (q - 1)).unsqueeze(1)
        k = (1 + pi @ (k - 1)).unsqueeze(1)
    branches = torch.arange(latent.ROUTES, device=x.device)
    scores = _branch_scores(model, f, keys, q, k, branches)
    if read == 'scores':
        scores = (pi[..., None] * scores).sum(1, keepdim=True)
    attention = scores.softmax(-1)
    if read == 'attention':
        attention = (pi[..., None] * attention).sum(1, keepdim=True)
    logits = _value_logits(model, x, values, attention, branches)
    if read in ('channels', 'scores', 'attention'):
        logits, attention = logits.squeeze(1), attention.squeeze(1)
    return log_gate, logits, attention, None


def predict(model, x, read, parts='qk', gate_action='native'):
    """Return color logits or normalized log probabilities, plus row attention.

    Attention aggregation mixes normalized row weights and reads shared V
    once. Probability aggregation mixes the normalized color distributions.
    Cycle sends gate slots 1, 2, 3 to branches 2, 3, 1 and leaves public fixed.
    """
    assert read in READS and parts in PARTS and gate_action in ('native', 'cycle')
    if isinstance(model, SplitValue):
        assert read in ('hard', 'pick0', 'probability') and parts in ('none', 'qk')
    log_gate, logits, attention, _ = _read(model, x, read, parts, gate_action)
    if read in ('probability', 'uniform'):
        logits = (log_gate[..., None] + logits.log_softmax(-1)).logsumexp(1)
        attention = (log_gate.exp()[..., None] * attention).sum(1)
    return logits, attention


def _loss(model, x, y, read, parts, *, channel_write=False):
    log_gate, logits, _, pick = _read(model, x, read, parts, 'native')
    pi = log_gate.detach().exp()
    gate_pick = log_gate.detach().argmax(-1) if read != 'uniform' else latent._inputs(model, x, None)[0].detach().argmax(-1)
    write_terms = None
    if read in ('probability', 'uniform', 'expected'):
        target = y[:, None, None].expand(-1, latent.ROUTES, 1)
        log_y = logits.log_softmax(-1).gather(-1, target).squeeze(-1)
        joint = log_gate + log_y
        posterior = joint.detach().softmax(-1)
        loss = -(log_gate.exp() * log_y).sum(1).mean() if read == 'expected' else -joint.logsumexp(1).mean()
        credit = pi if read == 'expected' else posterior
        loads = posterior.argmax(-1)
        write_terms = pi[:, 0], log_gate, log_y, posterior
    elif channel_write:
        ce = F.cross_entropy(logits, y, reduction='none')
        loss = ce.mean()
        credit = posterior = pi
        loads = gate_pick
        write_terms = pi[:, 0], log_gate, ce, pi
    else:
        loss = F.cross_entropy(logits, y)
        credit = pi if pick is None else F.one_hot(pick, latent.ROUTES).to(pi.dtype)
        posterior = credit
        loads = gate_pick if pick is None else pick
    return loss, credit.sum(0), posterior.sum(0), loads, gate_pick, write_terms


def _write_gradients(loss, log_gate, log_y, credit, weights, *, mask_gate):
    """Use masked posterior credit on the selected blocks."""
    objective = -(credit * log_y).sum(1).mean()
    if mask_gate:
        objective = objective - (credit * log_gate).sum(1).mean()
    return _masked_gradients(loss, objective, weights, mask_gate=mask_gate)


def _masked_gradients(loss, objective, weights, *, mask_gate, mask_match=True):
    """Keep full-batch V credit and apply the local objective to selected blocks."""
    match = ('Q', 'K', 'D') if 'D' in weights else ('Q', 'K')
    masked = (*match, *latent.CONDITION) if mask_gate else match
    ordinary = ('V',) if mask_gate else ('V', *latent.CONDITION)
    if not mask_match:
        masked = latent.CONDITION
        ordinary = ('V', *match)
    # In gateonly, the K-only read leaves Q outside the mixture graph.
    values = torch.autograd.grad(loss, tuple(weights[name] for name in ordinary),
                                 retain_graph=True, materialize_grads=not mask_match)
    partial = torch.autograd.grad(objective, tuple(weights[name] for name in masked), materialize_grads=True)
    return dict(zip((*ordinary, *masked), (*values, *partial), strict=True))


@torch.no_grad()
def _apply(state, weights, grads, load, rates, parts, value):
    lr_q, lr_c, lr_v = (rates[key] for key in ('lr_q', 'lr_c', 'lr_v'))
    if parts in ('q', 'k'):
        # Use native condition/value Adam and advance only the selected Q/K block.
        changes = latent._apply_adam(state, weights, grads, load, latent.CONDITION, 0., lr_c, lr_v)
        advancing = (load > 0) & (lr_q != 0)
        active = advancing.nonzero(as_tuple=True)[0]
        state.qk_steps.add_(advancing)
        name = parts.upper()
        weight = weights[name]
        before = weight.clone()
        if active.numel():
            weight.index_add_(0, active, state.offsets(name, grads[name], active, state.qk_steps, lr_q))
        changes[name] = weight - before
    else:
        changes = latent._apply_adam(state, weights, grads, load, latent.CONDITION, lr_q, lr_c, lr_v)
    if value == 'split':
        weight = weights['private_value']
        before = weight.clone()
        rates_v = lr_q.new_full((latent.ROUTES - 1,), rates['lr_private_value'])
        advancing = (load[1:] > 0) & (rates_v != 0)
        active = advancing.nonzero(as_tuple=True)[0]
        state.private_value_steps.add_(advancing)
        if active.numel():
            offset = state.offsets('private_value', grads['private_value'], active, state.private_value_steps, rates_v)
            weight.index_add_(0, active, offset)
        changes['private_value'] = weight - before
    return changes


def step(model, state, x, y, *, rates, read, parts='qk', value='shared', write='all'):
    """Take one update from observed labels. No group or clean label enters.

    Native probability/qk/shared delegates to Q12c. Expected uses the prior
    for expert credit. Hard, pick0 and uniform have no gate objective. Split
    value training uses probability and either all QK gains or unit gains.
    Selective writes use the visible public prior or detached expert mass.
    """
    assert read in (*READS, 'expected') and parts == state.parts and value in VALUE_PATHS
    assert write in WRITES
    channel_write = read == 'channels' and write in ONE_SIDE_WRITES
    if write in (*FACTORIAL_WRITES, 'gateonly'):
        assert (read, parts, value) == ('probability', 'k', 'shared')
        assert type(model) is gain.Gain and model.mode == 'gain'
    else:
        assert write == 'all' or ((read == 'probability' or channel_write) and parts in ('q', 'k') and value == 'shared')
    assert write not in ONE_SIDE_WRITES or not isinstance(model, FreeMatch)
    assert (value == 'split') == isinstance(model, SplitValue)
    if hasattr(model, 'Wprivate'):
        assert (read, value) == ('probability', 'shared') and parts in ('q', 'k')
        assert write in ('all', 'both')
    if value == 'split':
        assert read == 'probability' and parts in ('none', 'qk')
    original_q = torch.as_tensor(rates['lr_q'], device=model.Q.device, dtype=torch.float64).expand(latent.ROUTES)
    lr_q = original_q.masked_fill(torch.arange(latent.ROUTES, device=x.device) == 0, 0.)
    if parts == 'none':
        lr_q = torch.zeros_like(lr_q)
    if read == 'probability' and parts == 'qk' and value == 'shared':
        return gain.step(model, state, x, y, lr_q=lr_q, lr_c=rates['lr_c'], lr_v=rates['lr_v'])

    loss, load, mass, loads, gate_pick, write_terms = _loss(model, x, y, read, parts, channel_write=channel_write)
    weights = latent._weights(model)
    trainable = {name: weight for name, weight in weights.items() if name != 'V' or value != 'split'}
    if value == 'split':
        trainable['private_value'] = weights['private_value'] = model.private_value
    if isinstance(model, FreeMatch):
        trainable['D'] = weights['D'] = model.D
    lr_c = 0. if read in ('hard', 'pick0', 'uniform') else rates['lr_c']
    admitted, assigned_load = len(x), load
    grads = None
    if write == 'mass':
        load = assigned_load.masked_fill(assigned_load < EXPERT_WRITE_MASS, 0.)
    elif write != 'all':
        public, log_gate, answer_terms, route_mass = write_terms
        admit = public < PUBLIC_WRITE_CUT
        if write in ('rotated', 'offset'):
            admit = admit.roll(WRITE_ROLL)
        admitted = int(admit.sum().item())
        if write in FACTORIAL_WRITES:
            posterior_credit = route_mass * admit[:, None]
            # All four arms keep the native posterior for K's Adam eligibility.
            load = assigned_load = posterior_credit.sum(0)
            k_credit = log_gate.detach().exp() * admit[:, None] if write.startswith('prior') else posterior_credit
            objective = -(k_credit * answer_terms).sum(1).mean()
            if write.endswith('expect'):
                expected = (log_gate.exp() * answer_terms.detach()).sum(1)
                objective = objective - expected.masked_fill(~admit, 0.).mean()
            else:
                objective = objective - (posterior_credit * log_gate).sum(1).mean()
            grads = _masked_gradients(loss, objective, weights, mask_gate=True)
            if admitted == 0:
                lr_c = 0.
        elif write == 'gateonly':
            if admitted != len(x):
                # K and V retain their full mixture gradients and K retains its full load.
                objective = -(route_mass * admit[:, None] * log_gate).sum(1).mean()
                grads = _masked_gradients(loss, objective, weights, mask_gate=True, mask_match=False)
                if admitted == 0:
                    lr_c = 0.
        elif admitted != len(x):
            credit = route_mass * admit[:, None]
            load = assigned_load = credit.sum(0)
            mask_gate = write in ('both', 'guard', 'offset')
            if channel_write:
                objective = answer_terms.masked_fill(~admit, 0.).mean()
                grads = _masked_gradients(loss, objective, weights, mask_gate=mask_gate)
            else:
                grads = _write_gradients(loss, log_gate, answer_terms, credit, weights, mask_gate=mask_gate)
            if mask_gate and admitted == 0:
                lr_c = 0.
    if grads is None:
        grads = dict(zip(trainable, torch.autograd.grad(loss, tuple(trainable.values()), materialize_grads=True), strict=True))
    if value == 'split':
        grads['V'] = torch.zeros_like(model.V)
    update_rates = dict(lr_q=lr_q, lr_c=lr_c, lr_v=rates['lr_v'] if value == 'shared' else 0.,
                        lr_private_value=rates['lr_v'])
    if isinstance(model, FreeMatch) and model.blank_match:
        update_rates['lr_q'] = torch.zeros_like(lr_q)
    changes = _apply(state, weights, grads, load, update_rates, parts, value)
    if isinstance(model, FreeMatch):
        with torch.no_grad():
            before = model.D.clone()
            advancing = (load[1:] > 0) & (lr_q[1:] != 0)
            state.D_steps.add_(advancing)
            active = advancing.nonzero(as_tuple=True)[0]
            if active.numel():
                free_rates = lr_q.new_full((latent.ROUTES - 1,), model.free_lr)
                shift = state.offsets('D', grads['D'], active, state.D_steps, free_rates)
                model.D.index_add_(0, active, shift)
            changes['D'] = model.D - before
    result = dict(loss=loss.detach(), loads=torch.bincount(loads, minlength=latent.ROUTES),
                  grad_norm=latent._norms(grads), delta_norm=latent._norms(changes),
                  qk_steps=state.qk_steps.clone(), condition_steps=state.condition_steps.clone(),
                  value_steps=state.value_steps.clone(), gate_loads=torch.bincount(gate_pick, minlength=latent.ROUTES),
                  responsibility_mass=mass)
    if write != 'all':
        result.update(admitted=admitted, assigned_load=assigned_load)
    if value == 'split':
        result.update(private_value_steps=state.private_value_steps.clone(),
                      private_value_grad_norm=grads['private_value'].flatten(1).norm(dim=1),
                      private_value_delta_norm=changes['private_value'].flatten(1).norm(dim=1))
    if isinstance(model, FreeMatch):
        result.update(D_steps=state.D_steps.clone(), D_grad_norm=grads['D'].flatten(1).norm(dim=1),
                      D_delta_norm=changes['D'].flatten(1).norm(dim=1),
                      lr_D=(lr_q[1:] != 0).to(lr_q.dtype) * model.free_lr)
    return result
