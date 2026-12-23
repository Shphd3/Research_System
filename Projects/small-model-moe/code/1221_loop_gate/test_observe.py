"""Run the small CPU teacher checks with python test_observe.py."""

import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import observe
from model import FastGroupedSwiGLUMoE, build_model, model_config


def fixed_parameters(module):
    with torch.no_grad():
        for i, param in enumerate(module.parameters()):
            values = torch.arange(param.numel(), dtype=param.dtype).reshape_as(param)
            param.copy_(((values + 13 * i) % 29 - 14) * .037)


def loop_subset(ffn, xf, ranks, scores, choices):
    """Independent token loop with explicit rank lists and expert products."""
    module, stage = ffn
    result = []
    for row, rank, weight, action in zip(xf.flatten(0, 1), ranks.flatten(0, 1), scores.flatten(0, 1),
                                         choices, strict=True):
        shared1 = F.linear(row, module.sh_w1_list[stage].weight)
        shared3 = F.linear(row, module.sh_w3_list[stage].weight)
        gate = F.linear(row, module.sh_gate[8].weight, module.sh_gate[8].bias).sigmoid()
        shared = F.linear(F.silu(shared1) * shared3, module.sh_w2_list[stage].weight) * gate
        slots = [int(digit) - 1 for digit in action]
        denominator = sum(weight[slot] for slot in slots) + 1.e-9
        routed = torch.zeros_like(row)
        for slot in slots:
            expert = int(rank[slot])
            a = F.linear(row, module.w1[expert].T)
            b = F.linear(row, module.w3[expert].T)
            value = F.linear(F.silu(a) * b, module.w2[expert].T)
            routed += value * (weight[slot] / denominator)
        result.append(shared + routed)
    return torch.stack(result).view_as(xf)


class ObserveTest(unittest.TestCase):
    @torch.inference_mode()
    def test_capture_l7_ffn_when_step_and_stage_are_keywords(self):
        length = observe.P + 2
        cfg = model_config('v6')
        cfg.update(vocab=9, seq=length, d_model=4, n_heads=2, n_kv_heads=1, head_dim=2,
                   d_expert=3, d_shared=3, n_routed=6, og_rank=2)
        net = build_model('v6', cfg).eval()
        fixed_parameters(net)
        x = (torch.arange(length) % cfg['vocab']).unsqueeze(0)
        xf_by_loop = {}

        def forward(model, ids):
            h = model.emb(ids)
            for t in (7, 8):
                block = model.body_layer_map[t - 1]
                xf = h + t
                xf_by_loop[t] = xf
                model._proj_q(xf, model.cos, model.sin, model.body_wq[block], t, block)
                model.body_wo[block](xf)
                output = model.ffn(xf, step_idx=t, shared_stage_idx=model.shared_stage_map[t])
            return output

        _, captured = observe.capture_native(net, forward, x)
        xf7 = xf_by_loop[7]
        expected_scores = net.ffn.gates[7](xf7.flatten(0, 1)).sigmoid().reshape(1, length, net.ffn.E)
        torch.testing.assert_close(captured['xf7'], xf7[:, observe.P:], atol=0., rtol=0.)
        torch.testing.assert_close(captured['scores7'], expected_scores[:, observe.P:], atol=0., rtol=0.)
        self.assertFalse(net.ffn._forward_pre_hooks)

    def test_rank_keeps_native_top3_and_masks_those_ids_for_fourth(self):
        scores = torch.tensor([[[.85, .7, .8, .65, .4], [.2, .2, .2, .2, .2]]])
        bias = torch.tensor([-.3, .15, -.2, .3, .3])
        ranks, biased = observe.ranked_candidates(scores, bias)
        self.assertEqual(ranks[0, 0].tolist(), [3, 1, 4, 2])
        self.assertEqual(scores[0, 0].topk(3).indices.tolist(), [0, 2, 1])
        expected = (scores + bias).topk(3).indices
        torch.testing.assert_close(ranks[..., :3], expected)
        for row, selected, fourth in zip(biased.flatten(0, 1), expected.flatten(0, 1),
                                         ranks[..., 3].flatten(), strict=True):
            remaining = [i for i in range(len(row)) if i not in selected.tolist()]
            self.assertEqual(fourth.item(), max(remaining, key=lambda i: row[i].item()))

    def test_all_actions_and_sparse_mixture_match_independent_loop(self):
        cfg = dict(d_model=3, n_routed=6, d_expert=4, top_k=3, d_shared=2, n_loops=10, n_shared_stages=3)
        module = FastGroupedSwiGLUMoE(cfg).eval()
        fixed_parameters(module)
        ffn = observe.L8Experts(module, 2)
        xf = torch.linspace(-.7, .8, 18).reshape(2, 3, 3)
        ranks = torch.tensor([[[3, 1, 2, 4], [2, 3, 1, 4], [4, 2, 1, 3]],
                              [[1, 3, 4, 2], [2, 4, 3, 1], [4, 1, 3, 2]]])
        scores = torch.tensor([[[.3, .1, .2, .7], [.9, .2, .5, .1], [.27, .3, .5, .2]],
                               [[.1, .3, .2, .4], [.1, .01, .2, .3], [2.e-9, 3.e-9, .02, .4]]])
        expected_actions = ('123', '12', '1', '13', '14', '124')
        self.assertEqual(observe.EXPERT_ACTIONS, expected_actions)
        with torch.inference_mode():
            masks = observe.action_masks(xf.device)
            shared, _ = observe.shared_output(ffn, xf)
            outputs = observe.candidate_outputs(module, xf, ranks)
            for i, action in enumerate(expected_actions):
                expected = loop_subset(ffn, xf, ranks, scores, [action] * 6)
                cached = shared + (outputs * observe.subset_weights(scores, masks[i]).unsqueeze(-1)).sum(dim=-2)
                torch.testing.assert_close(cached, expected, atol=1.e-8, rtol=2.e-6)
                torch.testing.assert_close(observe.apply_subset(ffn, xf, ranks, scores, masks[i]), expected,
                                           atol=1.e-8, rtol=2.e-6)
            dispatch = observe.grouped_outputs
            with patch.object(observe, 'grouped_outputs', wraps=dispatch) as measured:
                mixed = observe.apply_subset(ffn, xf, ranks, scores, masks.reshape(2, 3, 4))
            torch.testing.assert_close(mixed, loop_subset(ffn, xf, ranks, scores, expected_actions),
                                       atol=1.e-8, rtol=2.e-6)
            self.assertEqual(measured.call_count, 1)
            _, sent_rows, sent_ids = measured.call_args.args
            expected_ids = [int(rank[int(digit) - 1]) for rank, action in zip(ranks.flatten(0, 1), expected_actions)
                            for digit in action]
            self.assertEqual(sent_ids.tolist(), expected_ids)
            self.assertEqual(len(sent_rows), sum(map(len, expected_actions)))

    def test_reuse_replaces_only_read_at_one_position(self):
        cfg = model_config('v6')
        cfg.update(vocab=9, seq=16, d_model=4, n_heads=2, n_kv_heads=1, head_dim=2,
                   d_expert=3, d_shared=3, n_routed=6, og_rank=2)
        net = build_model('v6', cfg).eval()
        fixed_parameters(net)
        h = torch.linspace(-.6, 1., 12).reshape(1, 3, 4)
        sources = [h.flip(-1), h.square()]
        r8 = torch.linspace(-.8, .7, 24).reshape(1, 2, 3, 4)
        r7 = r8.clone()
        r7[:, :, 1] = r8[:, :, 1].flip(-1) + .3
        with torch.inference_mode():
            xn = observe.attention_input(net, h, sources, 8)
            old = observe.reuse_l8(net, h, sources, xn, r8)
            actual = observe.reuse_l8(net, h, sources, xn, r7)
            stage = net.shared_stage_map[8]
            block = net.body_layer_map[7]
            expected = []
            for pos in range(3):
                ht = h[:, pos:pos + 1]
                hist = [src[:, pos:pos + 1] for src in sources]
                query = net.n1[8](ht + net.tokmix_alpha_attn[8] * net.tok_mixer_attn(8, hist))
                gate = net.q_gates[7](query).sigmoid()[0, 0, :, None]
                raw = net.yn_raw(r7[0, :, pos, :2]) * gate
                fused = net.yn_src(r7[0, :, pos, 2:]) * (1. - gate)
                msg = raw.flatten() * net.raw_scale[7] + fused.flatten() * net.og_body[block](query)
                residual = ht + net.body_wo[block](msg)
                xf = net.n2[8](residual + net.tokmix_alpha_ffn[8] * net.tok_mixer_ffn(8, hist))
                expected.append(residual + net.ffn(xf, 8, stage))
        torch.testing.assert_close(actual, torch.cat(expected, dim=1))
        torch.testing.assert_close(actual[:, [0, 2]], old[:, [0, 2]], atol=0., rtol=0.)
        self.assertGreater((actual[:, 1] - old[:, 1]).abs().max().item(), 1.e-5)

    def test_full_vocabulary_kl_direction_and_head_chunk_limit(self):
        class CountingHead(nn.Identity):
            def forward(self, states):
                self.calls.append(len(states))
                return states

        head = CountingHead()
        head.calls = []
        net = nn.Module()
        net.head, net.nf = head, nn.Identity()
        native = torch.tensor([2.2, .1, -1.2]).view(1, 1, 3).expand(1, 513, 3)
        action = torch.tensor([-1.8, .6, 1.1]).view(1, 1, 3).expand_as(native)
        labels = torch.arange(513).reshape(1, 513) % 3
        nll, kl, ref_nll = observe.score_states(net, native, [native, action], labels)
        p, q = (z.double().softmax(-1) for z in (native[0, 0], action[0, 0]))
        expected = sum(pi * (pi / qi).log() for pi, qi in zip(p, q, strict=True)).item()
        reverse = sum(qi * (qi / pi).log() for pi, qi in zip(p, q, strict=True)).item()
        self.assertGreater(abs(expected - reverse), .1)
        torch.testing.assert_close(kl[..., 1], torch.full_like(ref_nll, expected))
        torch.testing.assert_close(kl[..., 0], torch.zeros_like(ref_nll), atol=0., rtol=0.)
        torch.testing.assert_close(nll[..., 0], -p.log()[labels].float())
        torch.testing.assert_close(nll[..., 1], -q.log()[labels].float())
        torch.testing.assert_close(nll[..., 0], ref_nll, atol=0., rtol=0.)
        self.assertEqual(head.calls, [512, 512, 512, 1, 1, 1])


if __name__ == '__main__':
    unittest.main()
