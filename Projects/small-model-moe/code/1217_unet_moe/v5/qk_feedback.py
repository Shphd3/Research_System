"""Train guarded K-only channel routing with online observed-answer feedback."""
from copy import deepcopy

import torch
from torch.nn import functional as F

import qk_aggregate as agg
import qk_data as data


latent = agg.latent
PROBE_START = 97
MIN_EXPOSURES = 4
AUX_WEIGHT = 4.
MATCHED_MODES = ('moved', 'sampled')
RECENT_MODES = ('recent', 'recent_prior', 'recent_late')
LATE_START = 193
MOVE_OFFSET = 17
SAMPLE_SEED_OFFSET = 55211


def cue_ids(x):
    return (x[:, 42] - 71) * data.PAIR_WORDS + (x[:, 43] - 83)


class Feedback:
    """Keep two counters per visible pair, scoped to one training arm."""

    def __init__(self, mode, device, probe_mac):
        self.mode = mode
        self.probe_mac = probe_mac
        self.exposures = torch.zeros(data.PAIR_WORDS**2, dtype=torch.int64, device=device)
        self.hits = torch.zeros_like(self.exposures)

    @property
    def counter_bytes(self):
        return sum(counter.numel() * counter.element_size() for counter in (self.exposures, self.hits))

    @torch.no_grad()
    def observe(self, x, correct, mix_step):
        """Select from counts through the preceding batch, then record current hits."""
        if not 1 <= mix_step <= data.MIX:
            return torch.zeros_like(correct)

        ids = cue_ids(x)
        probe = ~correct if mix_step >= PROBE_START else torch.zeros_like(correct)
        if self.mode != 'error':
            exposure = self.exposures[ids]
            probe &= (exposure >= MIN_EXPOSURES) & (2 * self.hits[ids] <= exposure)
        self.exposures.index_add_(0, ids, torch.ones_like(ids))
        self.hits.index_add_(0, ids, correct.long())
        return probe


class RecentFeedback(Feedback):
    """Pack the four most recent outcomes per cue, newest in the low bit."""

    def __init__(self, mode, device, probe_mac):
        super().__init__(mode, device, probe_mac)
        self.recent_bits = self.hits
        del self.hits

    @property
    def counter_bytes(self):
        return sum(counter.numel() * counter.element_size() for counter in (self.exposures, self.recent_bits))

    @torch.no_grad()
    def observe(self, x, correct, mix_step):
        if not 1 <= mix_step <= data.MIX:
            return torch.zeros_like(correct)
        ids = cue_ids(x)
        bit = torch.arange(MIN_EXPOSURES, device=ids.device)
        start = LATE_START if self.mode == 'recent_late' else PROBE_START
        probe = torch.zeros_like(correct)
        if mix_step >= start:
            prior_hits = ((self.recent_bits[ids, None] >> bit) & 1).sum(-1)
            probe = ~correct & (self.exposures[ids] >= MIN_EXPOSURES) & (prior_hits <= 1)

        # Stable grouping retains input order among repeated cues. Read up to
        # four outcomes backward from the last occurrence of each cue.
        order = ids.argsort(stable=True)
        cues, count = ids[order].unique_consecutive(return_counts=True)
        end = MIN_EXPOSURES + count.cumsum(0) - 1
        ordered = F.pad(correct[order].long(), (MIN_EXPOSURES, 0))
        incoming = ordered[end[:, None] - bit].masked_fill(bit >= count[:, None], 0)
        bits = (incoming << bit).sum(-1)
        window = (1 << MIN_EXPOSURES) - 1
        self.recent_bits[cues] = ((self.recent_bits[cues] << count.clamp_max(MIN_EXPOSURES)) | bits) & window
        self.exposures[cues] += count
        return probe


@torch.no_grad()
def probe_teacher(branches, observed, log_gate, mode):
    """Return the detached route teacher and whether any route predicts the answer."""
    target = observed[:, None, None].expand(-1, latent.ROUTES, 1)
    log_answer = branches.log_softmax(-1).gather(-1, target).squeeze(-1)
    recoverable = branches.argmax(-1).eq(observed[:, None]).any(-1)
    if mode in ('posterior', 'recent_prior'):
        log_answer = log_answer + log_gate
    teacher = log_answer.softmax(-1)
    if mode == 'cycle':
        teacher = teacher.roll(1, dims=-1)
    return teacher, recoverable


@torch.no_grad()
def recoverable_teachers(model, x, y, log_gate, rows, mode):
    _, branches, _, _ = agg._read(model, x[rows], 'probability', 'k', 'native')
    teacher, recoverable = probe_teacher(branches, y[rows], log_gate[rows], mode)
    return rows[recoverable], teacher[recoverable]


def gate_auxiliary(log_gate, admit, rows, teacher, metrics, *, audit=False):
    if not rows.numel():
        return None, metrics
    with torch.no_grad():
        metrics.update(recoverable=rows.numel(), public_rescued=int((~admit[rows]).sum()),
                       teacher_vs_gate_disagreements=int((teacher.argmax(-1) != log_gate[rows].argmax(-1)).sum()))
    if audit:
        return None, metrics
    loss = -AUX_WEIGHT * (teacher.detach() * log_gate[rows]).sum() / len(log_gate)
    metrics['aux_loss'] = float(loss.detach())
    return loss, metrics


def probe_metrics(probed, extra_mac):
    return dict(probed=probed, recoverable=0, public_rescued=0, teacher_vs_gate_disagreements=0,
                aux_loss=0., extra_forward_mac=extra_mac)


def auxiliary(model, x, y, log_gate, admit, probe, feedback, *, capture=None):
    """Read selected rows once and attach the teacher only to the live gate."""
    rows, = probe.nonzero(as_tuple=True)
    probed = rows.numel()
    metrics = probe_metrics(probed, probed * feedback.probe_mac)
    if probed:
        rows, teacher = recoverable_teachers(model, x, y, log_gate, rows, feedback.mode)
    elif capture is None:
        return None, metrics
    else:
        teacher = log_gate.detach()[:0]
    if capture is not None:
        capture(rows, teacher, probe, log_gate.detach())
    return gate_auxiliary(log_gate, admit, rows, teacher, metrics, audit=feedback.mode == 'audit')


def step(model, state, x, y, *, rates, number, feedback=None, capture=None, teaching=None):
    """Take the native channels/guard step plus an optional gate-only objective."""
    log_gate, logits, _, _ = agg._read(model, x, 'channels', 'k', 'native')
    ce = F.cross_entropy(logits, y, reduction='none')
    loss = ce.mean()
    pi = log_gate.detach().exp()
    gate_pick = log_gate.detach().argmax(-1)
    admit = pi[:, 0] < agg.PUBLIC_WRITE_CUT
    admitted = int(admit.sum())
    mass = pi.sum(0)
    load = mass if admitted == len(x) else (pi * admit[:, None]).sum(0)
    if teaching is None:
        correct = logits.detach().argmax(-1).eq(y)
        probe = feedback.observe(x, correct, number - data.WARM)
        if capture is None:
            aux, metrics = auxiliary(model, x, y, log_gate, admit, probe, feedback)
        else:
            def capture_batch(rows, teacher, selected, prior):
                capture(rows, teacher, selected, prior, correct)

            aux, metrics = auxiliary(model, x, y, log_gate, admit, probe, feedback, capture=capture_batch)
    else:
        rows, teacher, metrics = teaching
        aux, metrics = gate_auxiliary(log_gate, admit, rows, teacher, metrics)

    weights = latent._weights(model)
    if admitted == len(x):
        objective = loss if aux is None else loss + aux
        gradients = torch.autograd.grad(objective, tuple(weights.values()), materialize_grads=True)
        grads = dict(zip(weights, gradients, strict=True))
    else:
        objective = ce.masked_fill(~admit, 0.).mean()
        if aux is not None:
            objective = objective + aux
        grads = agg._masked_gradients(loss, objective, weights, mask_gate=True)

    lr_q = torch.as_tensor(rates['lr_q'], device=model.Q.device, dtype=torch.float64).expand(latent.ROUTES)
    lr_q = lr_q.masked_fill(torch.arange(latent.ROUTES, device=x.device) == 0, 0.)
    lr_c = rates['lr_c'] if admitted or aux is not None else 0.
    update_rates = dict(rates, lr_q=lr_q, lr_c=lr_c)
    changes = agg._apply(state, weights, grads, load, update_rates, 'k', 'shared')
    loads = torch.bincount(gate_pick, minlength=latent.ROUTES)
    return dict(loss=loss.detach(), loads=loads, gate_loads=loads.clone(),
                grad_norm=latent._norms(grads), delta_norm=latent._norms(changes),
                qk_steps=state.qk_steps.clone(), condition_steps=state.condition_steps.clone(),
                value_steps=state.value_steps.clone(), responsibility_mass=mass, admitted=admitted,
                assigned_load=load, feedback=metrics)


class MatchedFeedback:
    """Advance a separate rescue model and use its pre-update teaching events."""

    def __init__(self, mode, model, state, seed, probe_mac, base_mac):
        self.mode = mode
        self.model, self.state = deepcopy(model), deepcopy(state)
        self.history = Feedback('rescue', model.Q.device, probe_mac)
        self.base_mac = base_mac
        if mode == 'sampled':
            self.rng = torch.Generator(device='cpu').manual_seed(seed + SAMPLE_SEED_OFFSET)

    @torch.no_grad()
    def recipients(self, x, y, rows, teacher, probe, prior, correct):
        n = rows.numel()
        candidates, extra = 0, 0
        selected, targets = rows, teacher
        if self.mode == 'moved':
            selected = (rows + MOVE_OFFSET) % len(x)
        elif n:
            # Rescue already read every row in probe, including unrecoverable
            # mistakes. Only the remaining mistakes require another read.
            unseen, = (~correct & ~probe).nonzero(as_tuple=True)
            extra = unseen.numel()
            if extra:
                other, credit = recoverable_teachers(self.model, x, y, prior, unseen, 'rescue')
                selected = torch.cat((rows, other))
                targets = torch.cat((teacher, credit))
            candidates = selected.numel()
            assert candidates >= n
            order = selected.argsort()
            sample = torch.randperm(candidates, generator=self.rng, device='cpu')[:n].to(order.device)
            indices = order[sample]
            selected, targets = selected[indices], targets[indices]
        assert selected.numel() == n
        return selected, targets, dict(reference_aux_n=n, actual_aux_n=selected.numel(),
                                       same_row_overlap=int(torch.isin(selected, rows).sum()),
                                       candidate_pool=candidates, matched_extra_probed=extra)

    def step(self, model, state, x, y, *, rates, number):
        def capture(rows, teacher, probe, prior, correct):
            nonlocal teaching
            teaching = self.recipients(x, y, rows, teacher, probe, prior, correct)

        teaching = None
        reference = step(self.model, self.state, x, y, rates=rates, number=number,
                         feedback=self.history, capture=capture)['feedback']
        rows, teacher, counts = teaching
        extra = counts['matched_extra_probed']
        probed = reference['probed'] + extra
        base = len(x) * self.base_mac
        extra_mac = extra * self.history.probe_mac
        metrics = probe_metrics(probed, base + reference['extra_forward_mac'] + extra_mac)
        metrics.update(counts, reference_probed=reference['probed'], reference_base_forward_mac=base,
                       reference_probe_forward_mac=reference['extra_forward_mac'], matched_extra_probe_forward_mac=extra_mac)
        return step(model, state, x, y, rates=rates, number=number, teaching=(rows, teacher, metrics))

    def accounting(self, trace):
        totals = accounting(self.history, trace, self.base_mac)
        totals['feedback'] = self.mode
        fields = ('reference_base_forward_mac', 'reference_probe_forward_mac', 'matched_extra_probe_forward_mac',
                  'reference_probed', 'matched_extra_probed', 'reference_aux_n', 'actual_aux_n', 'same_row_overlap')
        for field in fields:
            totals[field] = sum(row[field] for row in trace)
            totals[f'mix_{field}'] = sum(row[field] for row in trace[:data.MIX])
        return totals


def accounting(feedback, trace, base_mac):
    mix_extra = sum(row['extra_forward_mac'] for row in trace[:data.MIX])
    main_extra = sum(row['extra_forward_mac'] for row in trace)
    return dict(feedback=feedback.mode, total_probes=sum(row['probed'] for row in trace),
                probe_forward_mac_per_example=feedback.probe_mac, mix_extra_forward_mac=mix_extra,
                extra_forward_mac=main_extra, feedback_counter_bytes=feedback.counter_bytes,
                mix_forward_mac=data.MIX * data.BATCH * base_mac + mix_extra,
                main_forward_mac=len(trace) * data.BATCH * base_mac + main_extra)


def settings(mode):
    options = dict(mode=mode, probe_mix_steps=[PROBE_START, data.MIX], min_preceding_exposures=MIN_EXPOSURES,
                max_preceding_accuracy=.5, auxiliary_weight=AUX_WEIGHT,
                history='Count visible pairs and current native channel hits against observed answers in mix only. Select probes before adding any row from the current batch.',
                probes='Probe current channel mistakes with sufficient low-accuracy history. Error probes every current mistake in the same phase.',
                teacher='A row is recoverable if any branch predicts the observed answer. Normalize observed-answer likelihoods across routes. Posterior also uses the old log prior. Cycle rolls the likelihood teacher by +1.',
                update='The auxiliary is a full-batch-normalized gate cross-entropy on recoverable probes, including public-blocked rows. Audit records the probes and applies zero auxiliary. Native K and V credit retain their original masks and clocks.',
                diagnostics='Public rescued counts recoverable probes outside the original public guard, including in audit. Teacher disagreement compares the mode-specific teacher argmax to the old gate on recoverable probes. Aux loss records the applied weighted objective.',
                accounting='Each probed row adds one four-branch probability read, using the existing forward MAC convention. The base per-example figure is the original channel read. Mix and main totals include probe forward MACs. Update seconds include probe, teacher and counter work.')
    if mode in RECENT_MODES:
        options.update(probe_mix_steps=[LATE_START if mode == 'recent_late' else PROBE_START, data.MIX],
                       max_preceding_accuracy=.25, recent_window=MIN_EXPOSURES, max_recent_hits=1,
                       history='Use the last four observations of the cue through the preceding batch. After selection, commit all observations in input order per cue during mix.',
                       teacher='Use observed-answer likelihood credit on recoverable mistakes. Recent prior also includes the old log prior.')
    if mode in MATCHED_MODES:
        options.update(reference='Run a separate rescue model and Adam from the same fork on every step through review.',
                       probes='Use the reference rescue probe schedule. Sampled checks remaining reference mistakes only when rescue teaches at least one row. The live model only runs its channel read.',
                       teacher='Moved shifts identical detached rescue teachers by 17 batch slots. Sampled draws the same number from all recoverable reference mistakes and uses their own detached likelihood teachers.',
                       recipient_shift=MOVE_OFFSET if mode == 'moved' else None,
                       sampling_seed_offset=SAMPLE_SEED_OFFSET if mode == 'sampled' else None,
                       diagnostics='Counts report reference and recipient auxiliary rows, their overlap, and the sampled candidate pool. Public rescued counts live recipient rows blocked by its guard. Candidate pool is zero when no sampling occurs.',
                       accounting='Extra forward MACs include every reference channel read, its rescue probes and any added candidate probes. Mix and main totals include the live channel reads. Step times include reference updates and matching.')
    return options
