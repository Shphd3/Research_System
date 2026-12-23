"""CPU checks for the isolated V7 no-fusion source build."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from nomix import FUSION, LATEST, PAIR_ARMS, PAIR_STRIDE, build, replace_line


class NomixTests(unittest.TestCase):
    def test_preserves_every_other_line_and_reads_latest_beside_v0(self):
        arch = b'\r\n'.join((
            b'def read(slots, v, sw):',
            b'    for _ in (0,):',
            b'        for _ in (0,):',
            b'            for _ in (0,):',
            b'                if slots:',
            FUSION,
            b'    return slots[0], fused',
            b'',
        ))
        entry = b'\n'.join((
            PAIR_ARMS,
            b'def model_config(arch, arm):',
            b"    cfg = {'kv_refresh_loops': [1, 2, 4, 7], 'global_batch': 128}",
            PAIR_STRIDE,
            b'    return cfg',
            b'',
        ))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, trainer, out = root / 'v7_arch.py', root / 'pair_single.py', root / 'release'
            source.write_bytes(arch)
            trainer.write_bytes(entry)
            build(source, trainer, out)
            changed_arch = (out / source.name).read_bytes()
            changed_entry = (out / trainer.name).read_bytes()
            self.assertEqual(changed_arch, arch.replace(FUSION + b'\r\n', LATEST + b'\r\n'))
            self.assertEqual(changed_entry, entry.replace(PAIR_ARMS, b"ARMS = ('nomix',)").replace(
                PAIR_STRIDE, b"    cfg['stride'] = arch.config('base')['stride']"))
            self.assertEqual(source.read_bytes(), arch)
            self.assertEqual(trainer.read_bytes(), entry)
            with self.assertRaises(FileExistsError):
                build(source, trainer, out)

        original_scope, adapted_scope = {}, {}
        exec(arch, original_scope)
        exec(changed_arch, adapted_scope)
        slots, v, sw = [2, 6], 6, [[0.25, 0.75]]
        # The fixture supplies scalar per-slot weights with the original slice syntax.
        class Weights:
            def __getitem__(self, index):
                return sw[0][index[1].start]

        self.assertEqual(original_scope['read'](slots, v, Weights()), (2, 5.0))
        self.assertEqual(adapted_scope['read'](slots, v, Weights()), (2, 6))
        exec(changed_entry, adapted_scope)
        config = Mock(return_value={'stride': 1})
        self.assertEqual(adapted_scope['ARMS'], ('nomix',))
        self.assertEqual(adapted_scope['model_config'](SimpleNamespace(config=config), 'nomix'),
                         {'stride': 1, 'kv_refresh_loops': [1, 2, 4, 7], 'global_batch': 128})
        config.assert_called_once_with('base')

    def test_rejects_missing_or_duplicate_fusion_line(self):
        for source, count in ((b'', 0), (FUSION + b'\n' + FUSION, 2)):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, f'found {count}$'):
                replace_line(source, FUSION, LATEST)


if __name__ == '__main__':
    unittest.main()
