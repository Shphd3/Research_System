"""Prepare the earliest missing bins with private temporary paths while ACP queues."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from prepare_data import TOKENIZER, load_tokenizer, prefix, process, read_done, train_jobs


def prepare_and_publish(job, scratch):
    source, target, cap = job
    target = Path(target)
    private = scratch / target.name
    _, tokens, documents = process((source, str(private), cap))
    # Both workers may generate the same deterministic bin, but only the ACP worker
    # uses the production temp names. Publish the local copy without overwriting.
    for suffix in ('', '.counts.npy', '.stats.json', '.done'):
        origin = Path(str(private) + suffix)
        final = Path(str(target) + suffix)
        try:
            final.hardlink_to(origin)
        except FileExistsError:
            pass
    done = read_done(str(target))
    if done != (tokens, documents):
        raise RuntimeError(f'Disagreeing materialization for {target}: {done}')
    if target.with_name(target.name + '.stats.json').read_bytes() != private.with_name(private.name + '.stats.json').read_bytes():
        raise RuntimeError(f'Disagreeing digest for {target}')
    for suffix in ('', '.counts.npy', '.stats.json', '.done'):
        Path(str(private) + suffix).unlink()
    return target.name, tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    data = args.root / 'input/bins'
    scratch = args.root / 'input/local_staging'
    scratch.mkdir(exist_ok=True)
    jobs = list(train_jobs(data))
    candidates = iter(jobs)
    with ProcessPoolExecutor(args.workers, initializer=load_tokenizer,
                             initargs=(str(TOKENIZER),)) as pool:
        running = set()
        while True:
            if prefix(jobs) is None:
                while len(running) < args.workers:
                    job = next(candidates, None)
                    if job is None:
                        break
                    if read_done(job[1]) is None:
                        running.add(pool.submit(prepare_and_publish, job, scratch))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for task in finished:
                print('queued preparation:', *task.result(), flush=True)


if __name__ == '__main__':
    main()
