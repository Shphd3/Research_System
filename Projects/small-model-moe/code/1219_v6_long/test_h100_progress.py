"""CPU checks for padded grouped GEMM and the progress watchdog."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch, sentinel

import torch

import h100_progress


class ProgressTests(unittest.TestCase):
    def test_padded_outputs_and_gradients_match_per_expert_mm(self):
        rng = torch.Generator().manual_seed(42)
        for counts in ([3, 0, 132], [0, 128, 0, 0, 257, 0], [0, 0]):
            with self.subTest(counts=counts):
                ends = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
                x = torch.randn(sum(counts), 7, generator=rng, dtype=torch.float64, requires_grad=True)
                w = torch.randn(len(counts), 7, 5, generator=rng, dtype=torch.float64, requires_grad=True)
                expected = torch.cat([rows @ weight for rows, weight in zip(x.split(counts), w, strict=True)])
                def native(padded_x, weights, *, offs):
                    self.assertIs(weights, w)
                    self.assertEqual(offs.dtype, torch.int32)
                    self.assertEqual(offs.diff(prepend=offs.new_zeros(1)).tolist(), [n + 1 for n in counts])
                    self.assertEqual(len(padded_x), sum(counts) + len(counts))
                    dummy = padded_x.index_select(0, offs.long() - 1)
                    torch.testing.assert_close(dummy, torch.zeros_like(dummy), rtol=0, atol=0)
                    return torch.cat([rows @ weight for rows, weight in
                                      zip(padded_x.split([n + 1 for n in counts]), weights, strict=True)])

                with patch.object(torch, '_grouped_mm', side_effect=native, create=True) as native_call:
                    actual = h100_progress.grouped_mm(x, w, offs=ends)
                    native_call.assert_called_once()
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

                upstream = torch.randn(actual.shape, generator=rng, dtype=actual.dtype)
                dx, dw = torch.autograd.grad(actual, (x, w), upstream)
                expected_dx, expected_dw = torch.autograd.grad(expected, (x, w), upstream)
                torch.testing.assert_close(dx, expected_dx, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(dw, expected_dw, rtol=1e-12, atol=1e-12)
                empty = torch.tensor(counts) == 0
                torch.testing.assert_close(dw[empty], torch.zeros_like(dw[empty]), rtol=0, atol=0)

    def test_install_scopes_replacement_and_refreshes_after_success(self):
        emit = Mock(return_value=sentinel.result)
        runner = SimpleNamespace(emit_train=emit)
        globals_ = {'torch': torch}
        moe = SimpleNamespace(forward=SimpleNamespace(__globals__=globals_))
        source = SimpleNamespace(FastGroupedSwiGLUMoE=moe)
        original_torch = vars(torch).copy()
        with patch.dict(sys.modules, {'runner': runner, 'train_d3_v6_ceiling': source}), \
                patch.object(h100_progress.faulthandler, 'dump_traceback_later') as timer, \
                patch.object(h100_progress.atexit, 'register') as register:
            h100_progress.install()
            timer.assert_called_once_with(600, exit=True)
            register.assert_called_once_with(h100_progress.faulthandler.cancel_dump_traceback_later)
            self.assertIs(globals_['torch'].bmm, torch.bmm)
            self.assertIn('_grouped_mm', vars(type(globals_['torch'])))
            self.assertEqual('_grouped_mm' in vars(torch), '_grouped_mm' in original_torch)
            if '_grouped_mm' in original_torch:
                self.assertIs(torch._grouped_mm, original_torch['_grouped_mm'])

            record = {'step': 1}
            self.assertIs(runner.emit_train(sentinel.log, sentinel.writer, 'full', record), sentinel.result)
            emit.assert_called_once_with(sentinel.log, sentinel.writer, 'full', record)
            self.assertEqual(timer.call_args_list, [call(600, exit=True), call(600, exit=True)])
            emit.side_effect = RuntimeError('log failure')
            with self.assertRaisesRegex(RuntimeError, 'log failure'):
                runner.emit_train(sentinel.log, sentinel.writer, 'full', record)
            self.assertEqual(timer.call_count, 2)

    def test_reports_only_the_first_three_training_steps_with_empty_experts(self):
        runner = SimpleNamespace(emit_train=Mock())
        globals_ = {'torch': torch}
        moe = SimpleNamespace(forward=SimpleNamespace(__globals__=globals_))
        source = SimpleNamespace(FastGroupedSwiGLUMoE=moe)
        x, w = torch.empty(2, 1), torch.empty(3, 1, 1)
        with patch.dict(sys.modules, {'runner': runner, 'train_d3_v6_ceiling': source}), \
                patch.object(h100_progress.faulthandler, 'dump_traceback_later'), \
                patch.object(h100_progress.atexit, 'register'), \
                patch.object(torch, '_grouped_mm', return_value=torch.empty(5, 1), create=True), \
                patch('builtins.print') as output:
            h100_progress.install()
            grouped = globals_['torch']._grouped_mm
            with torch.no_grad():
                grouped(x, w, offs=torch.tensor([0, 0, 2], dtype=torch.int32))
            runner.emit_train(None, None, 'full', {'step': 1})
            output.assert_not_called()
            for step in range(2, 6):
                grouped(x, w, offs=torch.tensor([1, 1, 2], dtype=torch.int32))
                grouped(x, w, offs=torch.tensor([0, 0, 2], dtype=torch.int32))
                runner.emit_train(None, None, 'full', {'step': step})
            self.assertEqual(output.call_args_list, [
                call(f'full step={step} peak_empty_experts=2', flush=True) for step in (2, 3, 4)
            ])


if __name__ == '__main__':
    unittest.main()
