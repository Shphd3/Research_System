"""Compare direct and reversed E150 donor labels on source-direction probes."""
import argparse
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch

import e150_forks as forks


u = forks.u
KIND = 'v5_e157_polarity'
POLARITIES = ('direct', 'reverse')
ARMS = {
    'full': (('q', .0001), ('k', .0004), ('o', .0004), ('emb', .0001),
             ('head', .0001), ('all', .0001)),
    'matched': (('q', .0064), ('k', .0064), ('qk', .0004), ('v', .0004),
                ('o', .0064), ('ffn', .0064), ('emb', .0064), ('head', .0016)),
}
PARENT_KINDS = tuple(f'v5_e147_curriculum_{plan}{suffix}'
                     for plan in ('ordered', 'shuffled') for suffix in ('', '_pilot'))
SCORE_TARGET = 'source_direction'
LABELS = 'donor_labels.json'


def arms(family, pilot):
    return ARMS[family]


def _donor_step(step, x, y, bf16, source_x, source_y, polarity):
    assert x.shape == source_x.shape[1:] and y.shape == (2,)
    same_prompts = (source_x == x).all(dim=(1, 2))
    same_targets = (source_y == y).all(dim=1)
    assert (same_prompts & same_targets).any(), 'Expected the ordered source donor pair'
    return step(x, y.flip(0) if polarity == 'reverse' else y, bf16)


def load_dose(path, *, sha256, parent_path):
    """Restore E150 state and apply the recorded polarity to future source pairs."""
    arm, state = forks.load_dose(path, sha256=sha256, parent_path=parent_path)
    cfg = state['config']
    polarity = cfg['polarity']
    assert polarity in POLARITIES
    pair = cfg['representative_donor']
    assert pair['rows'] == state['donor_rows']
    device = arm.model.lm_head.weight.device
    source_x = torch.as_tensor([pair['prompts']], device=device)
    source_y = torch.as_tensor([pair['direct']], device=device)
    native_step = arm.step

    def step(x, y, bf16):
        return _donor_step(native_step, x, y, bf16, source_x, source_y, polarity)

    arm.step = step
    return arm, state


def run(tag, *, parent='e147c0', family, polarity, pilot=False):
    assert parent.isidentifier()
    if polarity not in POLARITIES:
        raise ValueError('E157 requires direct or reverse polarity')
    _, q_lr = ARMS[family][0]
    parent_manifest = u.ROOT / 'analysis' / parent / 'manifest.json'
    assert u.read(parent_manifest)['kind'] in PARENT_KINDS
    out = u.ROOT / 'analysis' / tag
    suffix = '_pilot' if pilot else ''
    script = Path(__file__).resolve()
    command = [sys.executable, str(script), tag, '--parent', parent, '--family', family,
               '--polarity', polarity]
    if pilot:
        command.append('--pilot')

    native_plan, native_step, native_report = forks.data_plan, forks.DonorUpdate.step, forks.report_probe
    native_snapshot, native_save, native_seal = forks.prior.snapshot_code, u.save, u.seal
    rates = forks.RATES[family]
    representative_rates = dict(forks.RATES, **{family: (rates[0], q_lr, *rates[2:])})
    source_x = direct = labels = device_pairs = None

    def data_plan(trials, packed, colors):
        nonlocal source_x, direct, labels
        plan = native_plan(trials, packed, colors)
        pairs = plan[0]
        source_x = packed['donor_x'][pairs]
        direct = packed['donor_y'][pairs]
        color_ids = np.asarray([colors[piece] for piece in forks.prior.COLOR_PIECES])
        np.testing.assert_array_equal(direct, color_ids[trials['donor'][pairs, 3]])
        reverse = direct[:, ::-1].tolist()
        labels = dict(rows=pairs.tolist(), direct=direct.tolist(), reverse=reverse)
        labels.update(polarity=polarity, used=labels[polarity])
        return plan

    def donor_step(arm, x, y, bf16):
        nonlocal device_pairs
        if device_pairs is None:
            device_pairs = tuple(torch.as_tensor(values, device=x.device) for values in (source_x, direct))
        return _donor_step(native_step.__get__(arm), x, y, bf16, *device_pairs, polarity)

    def report(events, label, tokens, result, target_ids, offsets):
        return native_report(events, f'{SCORE_TARGET}/{label}', tokens, result, target_ids, offsets)

    def snapshot(folder):
        code = native_snapshot(folder)
        for path in (script, script.with_name('test_e157_polarity.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, folder / 'src' / path.name)
        return code

    def save(path, payload):
        if path == out / 'config.json':
            # E150 passes this same config to save_dose and to the root seal.
            representative = {key: labels[key][0] for key in ('rows', 'direct', 'reverse', 'used')}
            representative['prompts'] = source_x[0].tolist()
            payload.update(command=command, polarity=polarity, score_target=SCORE_TARGET,
                           donor_labels=LABELS, representative_donor=representative)
        return native_save(path, payload)

    def seal(folder, metadata):
        if folder == out:
            assert metadata['kind'] == 'v5_e150_forks' + suffix
            native_save(folder / LABELS, labels)
            metadata = dict(metadata, kind=KIND + suffix, command=command, polarity=polarity,
                            score_target=SCORE_TARGET)
        return native_seal(folder, metadata)

    with patch.object(forks, 'arms', arms), patch.object(forks, 'RATES', representative_rates), \
            patch.object(forks, 'data_plan', data_plan), patch.object(forks.DonorUpdate, 'step', donor_step), \
            patch.object(forks, 'report_probe', report), patch.object(forks.prior, 'snapshot_code', snapshot), \
            patch.object(u, 'save', save), patch.object(u, 'seal', seal):
        return forks.run(tag, parent=parent, family=family, pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', default='e147c0')
    parser.add_argument('--family', choices=ARMS, required=True)
    parser.add_argument('--polarity', choices=POLARITIES, required=True)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    return run(**vars(parse_args(argv)))


if __name__ == '__main__':
    main()
