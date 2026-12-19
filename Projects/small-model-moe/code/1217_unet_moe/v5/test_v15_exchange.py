from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import v15_exchange as exchange
from test_nat_gain import backbone


def test_shapley_splits_interaction_and_preserves_rollback_sign():
    outcomes = []
    for mask in range(16):
        a, b, c, d = (bool(mask & (1 << i)) for i in range(4))
        outcomes.append([[20 + 2 * a - 4 * b + 6 * a * b - 8 * c * d],
                         [30 - 2 * a + 4 * b - 6 * a * b + 8 * c * d]])
    values = np.asarray(outcomes, dtype=np.float64)
    attribution = exchange.shapley(values)
    np.testing.assert_allclose(attribution[:, 0, 0], [5, -1, -4, -4], atol=1e-14, rtol=0)
    np.testing.assert_allclose(attribution[:, 1], -attribution[:, 0], atol=1e-14, rtol=0)
    padded = np.concatenate((values, np.broadcast_to(values[0], (6, 2, 1))))
    rows = dict(exchange.contrasts(padded[None, None], attribution[None, None], ['vps7']))
    assert rows['vps7', 'add_at_mix_gain'][0, 0, 0] == 2
    assert rows['vps7', 'rollback_at_final_gain'][0, 0, 0] == -8
    assert rows['vps7', 'final_minus_mix'][0, 0, 0] == -4


def test_all_hybrids_replace_whole_groups_without_mutation():
    model = exchange.V15(backbone('gg'), 10, compatibility='relative', query_power=2).eval()
    view = 'prefix+scores'
    reader = exchange.FrozenReader(model, view, (None, {view: (torch.zeros(10), torch.ones(10))}, {})).eval()
    params = dict(model.named_parameters())
    mix = {key: params[key].detach().clone() for key in exchange.WEIGHTS}
    final = {key: (value + .3) for key, value in mix.items()}
    before = {key: value.clone() for key, value in reader.state_dict().items()}
    old_mix = {key: value.clone() for key, value in mix.items()}
    old_final = {key: value.clone() for key, value in final.items()}
    words = torch.tensor([[2, 7, 2, 3, 9]])
    with torch.no_grad():
        for bits in product((0, 1), repeat=4):
            mask = sum(bit << i for i, bit in enumerate(bits))
            actual = exchange.exchange_weights(mix, final, mask)
            for keys, bit in zip(exchange.GROUPS.values(), bits, strict=True):
                for key in keys:
                    assert actual[key] is (final if bit else mix)[key]
            if mask == 0:
                torch.testing.assert_close(exchange.call_reader(reader, actual, words), reader(words), atol=0, rtol=0)
            if mask == 15:
                other = exchange.V15(backbone('gg'), 10, compatibility='relative', query_power=2).eval()
                other.load_state_dict(model.state_dict())
                for key, tensor in other.named_parameters():
                    if key in final:
                        tensor.copy_(final[key])
                expected = exchange.FrozenReader(other, view, reader.calibration)(words)
                torch.testing.assert_close(exchange.call_reader(reader, actual, words), expected, atol=0, rtol=0)
    torch.testing.assert_close(reader.state_dict(), before, atol=0, rtol=0)
    torch.testing.assert_close(mix, old_mix, atol=0, rtol=0)
    torch.testing.assert_close(final, old_final, atol=0, rtol=0)


@pytest.mark.parametrize('compatibility', ['past', 'relative'])
@pytest.mark.parametrize('control', ['wrong_word', 'lag2'])
def test_content_control_matches_causal_energy_and_prefix(compatibility, control):
    cfg = dict(compatibility=compatibility, query_power=2, p0=.55)
    arm = exchange.ContentControl(backbone('gg'), 6, cfg, 7, control).eval()
    words = torch.tensor([[2, 7, 2, 3, 9]])
    changed = words.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % arm.model.vocab
    with torch.no_grad():
        arm.B.fill_(.4)
        arm.D.fill_(.7)
        ctx = arm.encode(words)
        query = F.normalize(arm.model.final_norm(ctx.skip), dim=-1)
        ids = (words + arm.model.vocab // 2) % arm.model.vocab if control == 'wrong_word' else words
        vectors = F.normalize(arm.model.lm_head.weight[ids], dim=-1)
        energy = arm.model.dim ** .5 * (query @ vectors.transpose(-1, -2))
        log_gate = arm.gate(torch.zeros((*words.shape, 6))).log_softmax(-1)
        relation = arm.relation(ctx, log_gate.exp())
        expected = torch.zeros_like(relation)
        lag = 2 if control == 'lag2' else 1
        for j in range(lag, words.shape[1]):
            past = energy[:, j - lag, j, None]
            signal = past if compatibility == 'past' else energy[:, :, j] - past
            expected[:, :, j] = relation[:, :, j] * signal
        torch.testing.assert_close(arm._compatibility_relation(ctx, relation), expected)
        weights = (2 * log_gate - arm.log_prior).exp()
        wanted = ((weights @ arm.B).transpose(1, 2).unsqueeze(-1) * relation.unsqueeze(1) +
                  (weights @ arm.D).transpose(1, 2).unsqueeze(-1) * expected.unsqueeze(1))
        torch.testing.assert_close(arm._relation_bias(ctx, log_gate, log_gate.exp()), wanted)
        raw = torch.zeros((*words.shape, 6))
        first, second = (arm.predict(arm.encode(x), raw)['logits'] for x in (words, changed))
        torch.testing.assert_close(first[:, :3], second[:, :3], atol=2e-6, rtol=0)
        short = arm.encode(words[:, :1])
        assert not arm._compatibility_relation(short, expected[:, :1, :1]).any()
