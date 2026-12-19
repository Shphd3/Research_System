from copy import deepcopy
import sys

import pytest
import torch

import qk_aggregate as agg
import qk_aggregate_run as run
import qk_feedback as feedback
from test_qk_aggregate import assert_same, set_public_logit, warmed
from test_qk_core import batch


data = feedback.data


def fresh(mode, public):
    model, state = agg.fork(warmed(), 19, parts='k')
    set_public_logit(model, public)
    return model, state, feedback.Feedback(mode, model.Q.device, run.forward_mac(model, 'probability', diagnostic=False))


def native_step(model, state, x, y, rates=agg.RATES):
    return agg.step(model, state, x, y, rates=rates, read='channels', parts='k', write='guard')


def mock_recoverable_probes(monkeypatch):
    original = agg._read
    reads = []

    def read(model, x, kind, parts, gate_action):
        reads.append((kind, x.clone(), torch.is_grad_enabled()))
        if kind == 'channels':
            return original(model, x, kind, parts, gate_action)
        logits = model.V.new_zeros((len(x), 4, data.COLORS))
        logits[torch.arange(len(x)), 1, x[:, 44]] = 8.
        return None, logits, None, None

    monkeypatch.setattr(agg, '_read', read)
    return reads


def test_history_uses_preceding_batches_and_stops_at_review():
    words = torch.zeros((4, 45), dtype=torch.long)
    words[:, 42] = torch.tensor([71, 71, 72, 72])
    words[:, 43] = 83
    wrong = torch.zeros(4, dtype=torch.bool)
    history = feedback.Feedback('rescue', 'cpu', 3840)
    assert not history.observe(words, wrong, 0).any()
    assert not history.exposures.any()
    hits = torch.tensor([True, False, True, True])
    assert not history.observe(words, hits, 95).any()
    assert not history.observe(words, hits, 96).any()
    assert history.exposures[[0, 12]].tolist() == [4, 4]
    assert history.hits[[0, 12]].tolist() == [2, 4]
    assert history.observe(words, wrong, 97).tolist() == [True, True, False, False]
    assert history.observe(words, wrong, data.MIX).tolist() == [True, True, False, False]
    assert not history.observe(words, wrong, data.MIX + 1).any()
    assert history.exposures[[0, 12]].tolist() == [8, 8]
    assert history.hits[[0, 12]].tolist() == [2, 4]

    repeated = words[:1].repeat(4, 1)
    unseen = feedback.Feedback('rescue', 'cpu', 3840)
    assert not unseen.observe(repeated, wrong, 97).any()
    assert unseen.observe(repeated, wrong, 98).all()
    error = feedback.Feedback('error', 'cpu', 3840)
    assert not error.observe(words, wrong, 96).any()
    assert error.observe(words, hits, 97).tolist() == (~hits).tolist()
    assert not error.observe(words, wrong, data.MIX + 1).any()
    assert error.counter_bytes == 2 * 144 * 8


@pytest.mark.parametrize('public', [0., 8.])
def test_audit_is_native_at_every_update_even_with_probes(monkeypatch, public):
    reads = mock_recoverable_probes(monkeypatch)
    model, state, history = fresh('audit', public)
    reference, reference_state = deepcopy(model), deepcopy(state)
    words, _ = batch()
    words = words[:4].clone()
    words[:, 42:44] = words.new_tensor([71, 83])
    rng = torch.random.get_rng_state()
    for mix_step in (95, 96, 97, 98, data.MIX + 1):
        with torch.no_grad():
            logits, _ = agg.predict(model, words, 'channels', 'k')
        y = (logits.argmax(-1) + 1) % data.COLORS
        words[:, 44] = y
        expected = native_step(reference, reference_state, words, y)
        reads.clear()
        actual = feedback.step(model, state, words, y, rates=agg.RATES, number=data.WARM + mix_step, feedback=history)
        metrics = actual.pop('feedback')
        assert_same(actual, expected)
        assert_same(model.state_dict(), reference.state_dict())
        assert_same(state.state_dict(), reference_state.state_dict())
        assert metrics['aux_loss'] == 0.
        assert reads[0][0] == 'channels' and reads[0][2]
        seen = mix_step in (97, 98)
        assert metrics['probed'] == metrics['recoverable'] == (len(words) if seen else 0)
        assert metrics['extra_forward_mac'] == metrics['probed'] * history.probe_mac
        assert len(reads) == 1 + seen
        if seen:
            kind, inputs, grad = reads[1]
            assert kind == 'probability' and not grad
            assert_same(inputs, words)
    assert torch.equal(rng, torch.random.get_rng_state())


def test_teacher_removes_saturation_and_auxiliary_reaches_only_gate(monkeypatch):
    branches = torch.zeros((1, 4, data.COLORS), requires_grad=True)
    with torch.no_grad():
        branches[0, 1, 2] = 5.
        branches[0, [0, 2, 3], 0] = 1.
    old = torch.tensor([[14., 0., 0., 0.]]).log_softmax(-1)
    observed = torch.tensor([2])
    likelihood, recoverable = feedback.probe_teacher(branches, observed, old, 'rescue')
    posterior, _ = feedback.probe_teacher(branches, observed, old, 'posterior')
    cycle, _ = feedback.probe_teacher(branches, observed, old, 'cycle')
    assert recoverable.item() and not likelihood.requires_grad
    assert likelihood.argmax().item() == 1 and posterior.argmax().item() == 0
    assert_same(cycle, likelihood.roll(1, dims=-1))
    _, impossible = feedback.probe_teacher(branches, torch.tensor([3]), old, 'rescue')
    assert not impossible.item()

    mock_recoverable_probes(monkeypatch)
    model, _, history = fresh('rescue', 8.)
    words, _ = batch()
    words = words[:4].clone()
    words[:, 44] = 2
    prior, _, _, _ = agg._read(model, words, 'channels', 'k', 'native')
    admit = prior.detach()[:, 0].exp() < agg.PUBLIC_WRITE_CUT
    probe = torch.tensor([True, False, False, False])
    aux, metrics = feedback.auxiliary(model, words, words[:, 44], prior, admit, probe, history)
    bias, k, v = torch.autograd.grad(aux, (model.gate.head.bias, model.K, model.V), allow_unused=True)
    expected, _ = feedback.probe_teacher(prior.new_zeros((1, 4, data.COLORS)).index_put(
        (torch.tensor([0]), torch.tensor([1]), torch.tensor([2])), prior.new_tensor([8.])),
        words[:1, 44], prior[:1], 'rescue')
    torch.testing.assert_close(bias, (4. / len(words)) * (prior[0].detach().exp() - expected[0]))
    assert k is None and v is None
    assert metrics['teacher_vs_gate_disagreements'] == metrics['public_rescued'] == 1


@pytest.mark.parametrize('public,admitted', [(0., 4), (8., 0), (8., 2)])
def test_auxiliary_keeps_native_expert_gradient_and_respects_gate_lr(monkeypatch, public, admitted):
    reads = mock_recoverable_probes(monkeypatch)
    for gate_lr in (0., agg.RATES['lr_c']):
        model, state, history = fresh('rescue', public)
        words, _ = batch()
        words = words[:4].clone()
        words[:, 42:44] = words.new_tensor([71, 83])
        if admitted == 2:
            words[:2, 42] = 72
            with torch.no_grad():
                model.A[1].zero_()
                model.A[1, 0] = 1.
                model.B[0, 0] = 1.
                model.gate.head.weight[0, 0] = -8.
        history.exposures[[0, 12]] = 4
        reference, reference_state = deepcopy(model), deepcopy(state)
        with torch.no_grad():
            logits, _ = agg.predict(model, words, 'channels', 'k')
        y = logits.argmax(-1)
        y[::2] = (y[::2] + 1) % data.COLORS
        words[:, 44] = y
        rates = dict(agg.RATES, lr_q=(.03,) * 4, lr_c=gate_lr)
        expected = native_step(reference, reference_state, words, y, rates)
        reads.clear()
        actual = feedback.step(model, state, words, y, rates=rates, number=data.WARM + 97, feedback=history)
        metrics = actual['feedback']
        assert len(reads) == 2
        assert_same(reads[1][1], words[::2])
        assert metrics['probed'] == metrics['recoverable'] == 2
        assert metrics['public_rescued'] == (4 - admitted) // 2
        assert actual['admitted'] == admitted and metrics['aux_loss'] > 0.
        for key in ('loss', 'assigned_load', 'responsibility_mass', 'qk_steps', 'value_steps'):
            assert_same(actual[key], expected[key])
        for key in ('Q', 'K', 'V'):
            assert_same(getattr(model, key), getattr(reference, key))
            assert_same(actual['grad_norm'][key], expected['grad_norm'][key])
            for suffix in ('_m', '_v'):
                name = key + suffix
                assert_same(getattr(state, name), getattr(reference_state, name))
        assert state.qk_steps[0].item() == 0
        assert state.condition_steps.item() == int(gate_lr != 0.)
        assert torch.equal(model.gate.head.bias, reference.gate.head.bias) == (gate_lr == 0.)


def test_forward_mac_ledger_and_cli():
    base = agg.latent.core.Head(cond_width=32)
    model, _ = agg.fork(base, 19, parts='k')
    probe_mac = run.forward_mac(model, 'probability', diagnostic=False)
    assert probe_mac == 3840
    history = feedback.Feedback('rescue', 'cpu', probe_mac)
    count = run.forward_mac(model, 'channels', diagnostic=False)
    trace = [dict(probed=0, extra_forward_mac=0) for _ in range(data.MIX + data.REVIEW)]
    trace[96] = dict(probed=2, extra_forward_mac=2 * probe_mac)
    budget = feedback.accounting(history, trace, count)
    assert budget['total_probes'] == 2 and budget['extra_forward_mac'] == 7680
    assert budget['mix_forward_mac'] == data.MIX * data.BATCH * count + 7680
    assert budget['main_forward_mac'] == len(trace) * data.BATCH * count + 7680

    args = ['trial', '--source', 'q54a', '--label', 'afree', '--worlds', '1', '--operation', 'train']
    assert run.parse_args(args).feedback == 'none'
    run.validate_feedback('intervene', None, 'native', 'all', 'none')
    for mode in run.FEEDBACK_MODES[1:]:
        parsed = run.parse_args([*args, '--arms', 'kblend', '--init', 'identity', '--write', 'guard', '--feedback', mode])
        run.validate_feedback(parsed.operation, parsed.arms, parsed.init, parsed.write, parsed.feedback)
    for operation, arms, init, write in (
        ('intervene', ['kblend'], 'identity', 'guard'), ('train', None, 'identity', 'guard'),
        ('train', ['kblend', 'qblend'], 'identity', 'guard'), ('train', ['qblend'], 'identity', 'guard'),
        ('train', ['kblend'], 'native', 'guard'), ('train', ['kblend'], 'identity', 'all'),
    ):
        with pytest.raises(AssertionError, match='--feedback requires'):
            run.validate_feedback(operation, arms, init, write, 'rescue')
    with pytest.raises(SystemExit):
        run.parse_args([*args, '--feedback', 'unknown'])
    assert run.SOURCE_DATASETS['q57a'] == 'v5h1'
    assert run.SOURCE_DATASETS['q58a'] == 'v5h2'


@pytest.mark.parametrize('mode,start', [('recent', 97), ('recent_prior', 97), ('recent_late', 193)])
def test_recent_history_forgets_old_hits_and_keeps_batch_order(mode, start):
    history = feedback.RecentFeedback(mode, 'cpu', 3840)
    words = torch.zeros((8, 45), dtype=torch.long)
    words[:, 42] = torch.tensor([71, 72] * 4)
    words[:, 43] = 83
    assert not history.observe(words, torch.ones(8, dtype=torch.bool), 1).any()
    outcomes = torch.tensor([True, False, False, False, False, True, False, True])
    assert not history.observe(words, outcomes, 96).any()
    assert history.recent_bits[[0, 12]].tolist() == [8, 3]
    wrong = torch.zeros(2, dtype=torch.bool)
    if mode == 'recent_late':
        assert not history.observe(words[:2], torch.ones_like(wrong), 192).any()
        assert history.recent_bits[[0, 12]].tolist() == [1, 7]
    assert history.observe(words[:2], wrong, start).tolist() == [True, False]
    assert history.observe(words[:2], wrong, 384).tolist() == [True, False]
    prior = history.recent_bits.clone()
    assert not history.observe(words[:2], wrong, 385).any()
    assert_same(history.recent_bits, prior)
    assert history.counter_bytes == 2 * 144 * 8
    fresh_history = feedback.RecentFeedback(mode, 'cpu', 3840)
    assert not fresh_history.observe(words, torch.zeros_like(outcomes), start).any()
    assert fresh_history.observe(words, torch.zeros_like(outcomes), start + 1).all()


def test_recent_prior_has_the_same_teacher_as_posterior():
    branches = torch.arange(4 * data.COLORS, dtype=torch.float64).reshape(1, 4, data.COLORS).sin()
    label = branches[0, 1].argmax().reshape(1)
    prior = torch.tensor([[12., 1., 0., -1.]], dtype=torch.float64).log_softmax(-1)
    for recent, original in (('recent', 'rescue'), ('recent_prior', 'posterior'), ('recent_late', 'rescue')):
        assert_same(feedback.probe_teacher(branches, label, prior, recent),
                    feedback.probe_teacher(branches, label, prior, original))


@pytest.mark.parametrize('mode', feedback.MATCHED_MODES)
def test_matched_steps_preserve_reference_and_charge_reads(monkeypatch, mode):
    reads = mock_recoverable_probes(monkeypatch)
    model, state, ordinary_history = fresh('rescue', 8.)
    ordinary, ordinary_state = deepcopy(model), deepcopy(state)
    probe_mac = ordinary_history.probe_mac
    base_mac = run.forward_mac(model, 'channels', diagnostic=False)
    matched = feedback.MatchedFeedback(mode, model, state, 19, probe_mac, base_mac)
    words, _ = batch()
    words = words[:4].clone()
    words[:, 42:44] = words.new_tensor([71, 83])
    words[2:, 42] = 72
    ordinary_history.exposures[0] = matched.history.exposures[0] = 4
    rng = torch.random.get_rng_state()
    trace = []
    for mix_step in (96, 97, 384, 385):
        with torch.no_grad():
            logits, _ = agg.predict(ordinary, words, 'channels', 'k')
        y = (logits.argmax(-1) + 1) % data.COLORS
        words[:, 44] = y
        number = data.WARM + mix_step
        baseline = feedback.step(ordinary, ordinary_state, words, y, rates=agg.RATES,
                                 number=number, feedback=ordinary_history)['feedback']
        reads.clear()
        result = matched.step(model, state, words, y, rates=agg.RATES, number=number)['feedback']
        trace.append(result)
        assert_same(matched.model.state_dict(), ordinary.state_dict())
        assert_same(matched.state.state_dict(), ordinary_state.state_dict())
        n = baseline['recoverable']
        assert result['reference_aux_n'] == result['actual_aux_n'] == n
        assert result['reference_probed'] == baseline['probed']
        assert result['candidate_pool'] == (len(words) if n and mode == 'sampled' else 0)
        assert result['matched_extra_probed'] == (len(words) - baseline['probed'] if n and mode == 'sampled' else 0)
        assert result['probed'] == sum(len(rows) for kind, rows, _ in reads if kind == 'probability')
        assert all(not grad for kind, _, grad in reads if kind == 'probability')
        assert reads[-1][0] == 'channels'
        assert result['extra_forward_mac'] == len(words) * base_mac + result['probed'] * probe_mac
    assert trace[0]['actual_aux_n'] == trace[-1]['actual_aux_n'] == 0
    assert trace[1]['actual_aux_n'] == 2
    assert_same(torch.random.get_rng_state(), rng)
    full_trace = [trace[0]] * (data.MIX - 3) + trace
    budget = matched.accounting(full_trace)
    assert budget['feedback'] == mode and budget['reference_aux_n'] == budget['actual_aux_n']
    assert budget['main_forward_mac'] == len(full_trace) * (data.BATCH + len(words)) * base_mac + budget['total_probes'] * probe_mac
    assert budget['mix_forward_mac'] == budget['main_forward_mac'] - (data.BATCH + len(words)) * base_mac


def test_recipients_move_or_sample_recoverable_reference_mistakes(monkeypatch):
    model, state, history = fresh('rescue', 0.)
    words = torch.zeros((8, 45), dtype=torch.long)
    words[:, 44] = torch.arange(8)
    targets = torch.ones(8, dtype=torch.long)
    prior = torch.zeros((8, 4), dtype=torch.float64)
    rows = torch.tensor([1, 7])
    teacher = torch.eye(4, dtype=torch.float64)[[1, 3]]
    probe = torch.tensor([False, True, False, False, False, True, False, True])
    correct = torch.tensor([True, False, False, True, False, False, True, False])
    moved = feedback.MatchedFeedback('moved', model, state, 19, history.probe_mac, 123)
    selected, credit, metrics = moved.recipients(words, targets, rows, teacher, probe, prior, correct)
    assert selected.tolist() == [2, 0] and metrics['same_row_overlap'] == 0
    assert_same(credit, teacher)

    def read(reference, x, kind, parts, gate_action):
        assert kind == 'probability' and not torch.is_grad_enabled()
        assert x[:, 44].tolist() == [2, 4]
        logits = torch.zeros((2, 4, data.COLORS), dtype=torch.float64, requires_grad=True)
        logits[0, 2, 1] = 8.
        return None, logits, None, None

    monkeypatch.setattr(agg, '_read', read)
    sampled = feedback.MatchedFeedback('sampled', model, state, 19, history.probe_mac, 123)
    clone = feedback.MatchedFeedback('sampled', model, state, 19, history.probe_mac, 123)
    selected, credit, metrics = sampled.recipients(words, targets, rows, teacher, probe, prior, correct)
    repeat, repeat_credit, repeat_metrics = clone.recipients(words, targets, rows, teacher, probe, prior, correct)
    assert_same(selected, repeat)
    assert_same(credit, repeat_credit)
    assert metrics == repeat_metrics and metrics['candidate_pool'] == 3 and metrics['matched_extra_probed'] == 2
    assert len(set(selected.tolist())) == 2 and set(selected.tolist()) <= {1, 2, 7}
    assert credit.argmax(-1).tolist() == [{1: 1, 2: 2, 7: 3}[i] for i in selected.tolist()]
    assert not credit.requires_grad
    empty, _, inactive = sampled.recipients(words, targets, rows[:0], teacher[:0], probe, prior, correct)
    assert not empty.numel() and inactive['matched_extra_probed'] == 0
    live_gate = prior.clone().requires_grad_(True)
    attached_teacher = credit.clone().requires_grad_(True)
    aux, _ = feedback.gate_auxiliary(live_gate, correct, selected, attached_teacher,
                                     feedback.probe_metrics(0, 0))
    gate_grad, teacher_grad = torch.autograd.grad(aux, (live_gate, attached_teacher), allow_unused=True)
    assert teacher_grad is None
    assert_same(gate_grad[selected], -4 * credit / len(words))
