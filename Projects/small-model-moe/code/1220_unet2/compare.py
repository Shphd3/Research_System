"""Compare only matched native-window validation measurements from this d384 family."""
import csv
import json
import sys
from pathlib import Path


def evals(root, arm):
    result = {}
    # If an interrupted segment was replayed, prefer the actual resumed trajectory.
    for file in sorted((root / arm).glob('from_*.jsonl'), key=lambda p: p.stat().st_mtime_ns):
        with file.open() as stream:
            start = json.loads(next(stream))
            assert start['event'] == 'start' and start['arm'] == arm
            result = {step: row for step, row in result.items() if step <= start['resume_step']}
            for line in stream:
                if not line.endswith('\n'):
                    break
                if '"event": "eval"' in line:
                    row = json.loads(line)
                    step = row['step']
                    assert row['tokens_seen'] == 130944 * step
                    assert row['eval_targets'] == (4096 if step == 76294 else 1024) * 1023
                    assert sum(row['bucket_targets']) == row['eval_targets']
                    result[step] = row
    return result


def main(control, unet):
    roots = {'full': control / 'run_full', 'latest': control / 'run_latest'}
    if (unet / 'smoke.json').is_file():
        roots['unet2'] = unet
    runs = {}
    for arm, root in roots.items():
        smoke = json.loads((root / 'smoke.json').read_text())
        cfg = json.loads((root / 'config.json').read_text())
        assert smoke['passed'] and cfg['arms'] == [arm]
        signature = (cfg['data_sha256'], smoke['initial_model_sha256'], smoke['input_sha256'], smoke['row_indices'])
        if arm == 'full':
            reference, base = signature, cfg['model']
        assert signature == reference
        model = cfg['model']
        for key in base:
            if key != 'kv_refresh_loops':
                assert model[key] == base[key], key
        assert model['kv_refresh_loops'] == ([1, 2, 4, 7] if arm == 'unet2' else [1, 2, 4, 6])
        if arm == 'unet2':
            assert model['stride'] == 2 and model['residual'] == 384
        runs[arm] = evals(root, arm)
    out = csv.writer(sys.stdout)
    out.writerow(['step', 'train_targets', 'validation_targets', 'V6', 'Latest', 'unet2', 'unet2_minus_V6', 'unet2_minus_Latest'])
    for step in sorted(runs['full'].keys() & runs['latest'].keys()):
        a, b = runs['full'][step], runs['latest'][step]
        assert a['bucket_targets'] == b['bucket_targets']
        row = [step, a['tokens_seen'], a['eval_targets'], a['loss'], b['loss']]
        treatment = runs.get('unet2', {}).get(step)
        if treatment is None:
            out.writerow(row + [None] * 3)
        else:
            assert treatment['bucket_targets'] == a['bucket_targets']
            loss = treatment['loss']
            out.writerow(row + [loss, loss - a['loss'], loss - b['loss']])


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
