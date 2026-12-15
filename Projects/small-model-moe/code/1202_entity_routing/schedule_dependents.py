"""Admit paired runs as soon as their exact seed's source artifacts exist."""
import argparse
import time
from pathlib import Path

from queue_e03 import CODE, ROOT, worker


def dependencies():
    for seed in (17, 29, 43):
        course = ROOT / 'results' / 'qwen' / f'course_{seed}'
        yield (f'08-q-experts-{seed}', [course / 'adapter.pt', course / 'result.json'],
               ['python', '-u', str(CODE / 'qwen_train.py'), '--stage', 'experts', '--seed', str(seed)])
        for source, arm in (('G4', 'G6oracle'), ('G5gate', 'G6gate'), ('G5cluster', 'G6cluster')):
            complete = ROOT / 'results' / 'micro' / f'{source}_{seed}' / 'complete.json'
            yield (f'20-micro-{arm}-{seed}', [complete],
                   ['env', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=2', 'python', '-u',
                    str(CODE / 'micro_train.py'), '--arm', arm, '--seed', str(seed)])


def admit():
    pending = 0
    for name, files, args in dependencies():
        task = ROOT / 'queue' / (name + '.task')
        if task.exists():
            continue
        if all(f.is_file() and f.stat().st_size for f in files):
            worker.enqueue(name, args)
            print(name, flush=True)
        else:
            pending += 1
    return pending


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    options = parser.parse_args()
    while admit() and options.watch:
        time.sleep(20)
