import unittest
from unittest.mock import patch

import torch

from v6cache import create, materialized, ring_with_chunk, step, write_ring
from value_quant import decode, encode, make_plan, quant_forward, restore
from model import build_model, model_config


RING_NAMES = ('K0', 'K1', 'K2', 'F1', 'F2')


@torch.inference_mode()
def full_history_step(net, ids, start, history, plan):
    """Keep every stored position and slice the same key range as the ring reader."""
    end = start + ids.shape[1]
    cos, sin = net.cos, net.sin
    previous_hook = net.attention_transform
    plans = {} if plan is None else plan
    write = 0

    def save(name, chunk):
        history[name] = (torch.cat((history[name], chunk), dim=-2)
                         if name in history else chunk.contiguous())

    def attend(loop, q, k, values, mask, window, native):
        nonlocal write
        if loop == 0:
            save('V0', values.half())
        if loop == 0 or loop in net.ref_set:
            write = loop
            save(f'K{write}', k.half())
            if write:
                fused = values[..., net.dh:]
                if write in plans:
                    packed, scale = encode(history['V0'][..., start:end, :].float(), fused, plans[write])
                    save(f'F{write}_packed', packed)
                    save(f'F{write}_scale', scale)
                else:
                    save(f'F{write}', fused.half())

        first = 0 if window is None else max(0, start - window + 1)
        if start:
            queries = torch.arange(start, end, device=ids.device)[:, None]
            keys = torch.arange(first, end, device=ids.device)[None, :]
            mask = keys <= queries
            if window is not None:
                mask &= keys > queries - window
        keys = history[f'K{write}'][..., first:end, :].float()
        v0 = history['V0'][..., first:end, :].float()
        if loop == 0:
            return native(q, keys, v0, mask)
        if write not in plans:
            fused = history[f'F{write}'][..., first:end, :].float()
            return native(q, keys, torch.cat((v0, fused), dim=-1), mask)

        item = plans[write]
        packed = history[f'F{write}_packed'][..., first:end, :]
        scale = history[f'F{write}_scale'][..., first:end, :]
        z = decode(packed, scale, item)
        x, az = native(q, keys, torch.cat((v0, z), dim=-1), mask).split(net.dh, dim=-1)
        return torch.cat((x, restore(x, az, item)), dim=-1)

    try:
        net.cos, net.sin = cos[..., start:end, :], sin[..., start:end, :]
        net.attention_transform = attend
        return net(ids)
    finally:
        net.attention_transform = previous_hook
        net.cos, net.sin = cos, sin


class V6CacheTests(unittest.TestCase):
    def setUp(self):
        self.cfg = model_config('v6')
        self.cfg.update(vocab=17, seq=12, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                        n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        self.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]])
        source = torch.eye(16, dtype=torch.float64).repeat(2, 1, 1)
        source[:, :8, 8:] = 0.25 * torch.eye(8)
        source[:, 8:, :8] = source[:, :8, 8:].transpose(-1, -2)
        self.stats = {4: {'source': source}, 6: {'source': source}}

    def make_net(self, arm):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            return build_model(arm, self.cfg).eval()

    def cache_cases(self):
        direct = make_plan({6: self.stats[6]}, 'direct', 3)
        matrix = make_plan(self.stats, 'matrix', 4)
        return (('v6', None), ('latest', None), ('v6', direct), ('v6', matrix))

    def test_chunked_and_tokenwise_append_match_materialized_in_fp32(self):
        for arm, plan in self.cache_cases():
            net = self.make_net(arm)
            reference = materialized(net, self.ids, plan, dtype=torch.float32)
            for chunks in ((8,), (3, 1, 4), (1,) * 8):
                with self.subTest(arm=arm, writes=tuple(plan or ()), chunks=chunks):
                    cache = create(net, 2, 10, 'cpu', plan=plan, dtype=torch.float32)
                    logits = []
                    end = 0
                    for chunk in self.ids.split(chunks, dim=1):
                        logits.append(step(net, chunk, cache))
                        end += chunk.shape[1]
                        self.assertEqual(cache.t, end)
                    torch.testing.assert_close(torch.cat(logits, dim=1), reference, atol=3e-6, rtol=2e-5)

    def test_fp16_full_prefill_matches_materialized(self):
        for arm, plan in self.cache_cases():
            with self.subTest(arm=arm, writes=tuple(plan or ())):
                net = self.make_net(arm)
                cache = create(net, 2, 10, 'cpu', plan=plan)
                actual = step(net, self.ids, cache)
                reference = materialized(net, self.ids, plan)
                self.assertEqual(cache.t, self.ids.shape[1])
                torch.testing.assert_close(actual, reference, atol=3e-6, rtol=2e-5)

    def test_fp16_ring_matches_full_history_for_identical_chunks(self):
        for arm, plan in self.cache_cases():
            net = self.make_net(arm)
            for chunks in ((8,), (3, 1, 4), (1,) * 8):
                cache = create(net, 2, 10, 'cpu', plan=plan)
                history = {}
                start = 0
                for chunk in self.ids.split(chunks, dim=1):
                    with self.subTest(arm=arm, writes=tuple(plan or ()), chunks=chunks, start=start):
                        expected = full_history_step(net, chunk, start, history, plan)
                        actual = step(net, chunk, cache)
                        end = start + chunk.shape[1]
                        self.assertEqual(cache.t, end)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        self.assertEqual(cache.buffers.keys(), history.keys())
                        for name, buffer in cache.buffers.items():
                            if name in RING_NAMES:
                                size = buffer.shape[-2]
                                first = max(0, end - size)
                                positions = torch.arange(first, end) % size
                                live = buffer.index_select(-2, positions)
                            else:
                                first = 0
                                live = buffer[..., :end, :]
                            torch.testing.assert_close(live, history[name][..., first:end, :], rtol=0, atol=0,
                                                       msg=f'Live cache content for {name}')
                    start += chunk.shape[1]

    @torch.inference_mode()
    def test_fp32_matches_native_and_quant_forward(self):
        net = self.make_net('v6')
        plan = make_plan(self.stats, 'matrix', 2)
        for selected, expected in ((None, net(self.ids)), (plan, quant_forward(net, self.ids, plan))):
            cache = create(net, 2, 8, 'cpu', selected, dtype=torch.float32)
            torch.testing.assert_close(materialized(net, self.ids, selected, torch.float32), expected)
            actual = [step(net, chunk, cache) for chunk in self.ids.split((4, 4), dim=1)]
            torch.testing.assert_close(torch.cat(actual, dim=1), expected, atol=3e-6, rtol=2e-5)

    def test_ring_wrap_and_window_of_one(self):
        buffer = torch.empty((1, 1, 3, 1), dtype=torch.float16)
        address = buffer.untyped_storage().data_ptr()
        prefix = torch.arange(5, dtype=buffer.dtype).reshape(1, 1, 5, 1)
        write_ring(buffer, 0, prefix)
        self.assertEqual(buffer.flatten().tolist(), [3, 4, 2])
        chunk = torch.tensor([5., 6.], dtype=buffer.dtype).reshape(1, 1, 2, 1)
        self.assertEqual(ring_with_chunk(buffer, 5, chunk).flatten().tolist(), [2, 3, 4, 5, 6])
        write_ring(buffer, 5, chunk)
        self.assertEqual(buffer.flatten().tolist(), [6, 4, 5])
        self.assertEqual(buffer.untyped_storage().data_ptr(), address)
        self.cfg['swa_window'] = 1
        net = self.make_net('latest')
        cache = create(net, 2, 8, 'cpu', dtype=torch.float32)
        self.assertEqual(cache.buffers['K0'].numel(), 0)
        actual = [step(net, chunk_ids, cache) for chunk_ids in self.ids.split((3, 5), dim=1)]
        reference = materialized(net, self.ids, dtype=torch.float32)
        torch.testing.assert_close(torch.cat(actual, dim=1), reference, atol=3e-6, rtol=2e-5)

    def test_storage_capacity_and_model_state_restoration(self):
        net = self.make_net('v6')
        plan = make_plan({4: self.stats[4]}, 'matrix', 3)
        cache = create(net, 2, 6, 'cpu', plan)
        self.assertIs(cache.plan, plan)
        self.assertNotIn('F4', cache.buffers)
        self.assertEqual(cache.buffers['F4_packed'].dtype, torch.uint8)
        self.assertEqual(cache.buffers['F4_scale'].dtype, torch.float16)
        self.assertEqual(cache.buffers['F4_packed'].shape, (2, 2, 6, 3))
        self.assertEqual(cache.buffers['F4_scale'].shape, (2, 2, 6, 1))
        self.assertEqual(cache.nbytes(), 4 * (5 * 2 * 16 + 4 * 6 * 16 + 6 * 5))
        self.assertEqual(cache.plan_bytes(), (2 * 8 * 8 + 8 * 8 + 8) * 4)
        self.assertEqual(cache.logical_bytes(), 0)
        for name, buffer in cache.buffers.items():
            self.assertTrue(buffer.is_contiguous())
            self.assertEqual(buffer.storage_offset(), 0)
            self.assertEqual(cache.buffer_bytes()[name], buffer.numel() * buffer.element_size())
        addresses = {buffer.untyped_storage().data_ptr() for buffer in cache.buffers.values()}
        self.assertEqual(len(addresses), len(cache.buffers))

        def passthrough(loop, q, k, v, mask, window, native):
            return native(q, k, v, mask)

        cos, sin = net.cos, net.sin
        net.attention_transform = passthrough
        step(net, self.ids[:, :3], cache)
        self.assertEqual(cache.logical_bytes(), 4 * (5 * 2 * 16 + 4 * 3 * 16 + 3 * 5))
        self.assertIs(net.attention_transform, passthrough)
        with self.assertRaisesRegex(ValueError, 'capacity'):
            step(net, self.ids[:, 3:], cache)
        self.assertEqual(cache.t, 3)
        rings = {name: cache.buffers[name].clone() for name in ('K0', 'K1', 'K2', 'F1', 'F2')}
        with patch.object(net.head, 'forward', side_effect=RuntimeError('head failed')):
            with self.assertRaisesRegex(RuntimeError, 'head failed'):
                step(net, self.ids[:, 3:5], cache)
        self.assertEqual(cache.t, 3)
        for name, expected in rings.items():
            torch.testing.assert_close(cache.buffers[name], expected, rtol=0, atol=0)
        self.assertIs(net.attention_transform, passthrough)
        self.assertIs(net.cos, cos)
        self.assertIs(net.sin, sin)
        resumed = step(net, self.ids[:, 3:6], cache)
        self.assertEqual(cache.logical_bytes(), cache.nbytes())
        history = {}
        full_history_step(net, self.ids[:, :3], 0, history, plan)
        expected = full_history_step(net, self.ids[:, 3:6], 3, history, plan)
        torch.testing.assert_close(resumed, expected, atol=0, rtol=0)
        self.assertIs(net.attention_transform, passthrough)
        self.assertIs(net.cos, cos)
        self.assertIs(net.sin, sin)
        self.assertEqual({buffer.untyped_storage().data_ptr() for buffer in cache.buffers.values()}, addresses)


if __name__ == '__main__':
    unittest.main()
