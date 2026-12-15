"""Build the cluster's GPT-2 DCLM bins in upstream shard order."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np

EOT = 50256

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

_tok = None


def load_tokenizer(path):
    from tokenizers import Tokenizer
    global _tok
    _tok = Tokenizer.from_file(path)


def encode_batch(texts):
    return [entry.ids for entry in _tok.encode_batch(texts, add_special_tokens=False)]


def open_text(path):
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == ZSTD_MAGIC:
        import zstandard
        raw = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        return io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def documents(path):
    """Yield the text of each document in one part file."""
    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                rec = line                      # plain text line
            if isinstance(rec, dict):
                rec = rec.get("text", "")
            if isinstance(rec, str) and rec:
                yield rec


def read_done(dst):
    """(tokens, documents) if dst was finished by an earlier run and is intact, else None.
    A missing, empty or unreadable .done file, or a size that does not match, means: do it again."""
    try:
        with open(dst + ".done") as f:
            n_tok, n_doc = map(int, f.read().split())
        if os.path.getsize(dst) == 2 * n_tok:
            return n_tok, n_doc
    except (OSError, ValueError):
        pass
    return None


def tokenize_file(job):
    """Tokenize one part file into one .bin file. Returns (bin name, tokens, documents).
    With a token cap, stop reading the file once the cap is reached."""
    src, dst, cap = job
    done = read_done(dst)
    if done is not None:
        return (os.path.basename(dst),) + done
    n_tok = n_doc = 0
    tmp = dst + ".tmp"
    with open(tmp, "wb") as out:
        batch = []

        def flush():
            nonlocal n_tok, n_doc
            for ids in encode_batch(batch):
                arr = np.empty(len(ids) + 1, dtype=np.uint16)
                arr[0] = EOT
                arr[1:] = ids
                out.write(arr.tobytes())
                n_tok += arr.size
                n_doc += 1
            batch.clear()

        for text in documents(src):
            batch.append(text)
            if len(batch) >= 256:
                flush()
                if cap and n_tok >= cap:
                    break
        if batch:
            flush()
    os.replace(tmp, dst)
    with open(dst + ".done.tmp", "w") as f:        # written whole, then renamed: never seen half-written
        f.write(f"{n_tok} {n_doc}")
    os.replace(dst + ".done.tmp", dst + ".done")
    return os.path.basename(dst), n_tok, n_doc


RAW = Path('/data/share/dclm_baseline_1.0_10prct/dclm_baseline_1.0_10prct')
TOKENIZER = Path('/data/share/gpt2/gpt2tokenizer.json')
REVISION = 'a3b142c183aebe5af344955ae20836eb34dcf69b'
HELD_NAME = 'heldout_global10_local9_00000.jsonl.zst'
CONTEXT = 4096
HELD_SEQS = 1024
BUDGET = 20_000_000_000


def publish(path, payload):
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    tmp.replace(path)


def train_jobs(data):
    for src in sorted(RAW.glob('global-shard_01_of_10/local-shard_*/shard_*_processed.jsonl.zst')):
        dst = data / 'train' / f'{src.parent.name}__{src.name.split(".")[0]}.bin'
        yield str(src), str(dst), 0


def prefix(jobs):
    total = 0
    selected = []
    for src, dst, _ in jobs:
        done = read_done(dst)
        if done is None or not Path(dst + '.stats.json').is_file():
            return None
        tokens, documents = done
        stats = json.loads(Path(dst + '.stats.json').read_text())
        selected.append(dict(file=Path(dst).name, source=src, tokens=tokens,
                             documents=documents, **stats))
        total += tokens
        if total >= BUDGET:
            return selected
    return None


def process(job):
    src, dst, _ = job
    name, tokens, documents = tokenize_file(job)
    if not Path(dst + '.stats.json').is_file():
        data = np.memmap(dst, dtype='<u2', mode='r')
        count = np.zeros(50257, dtype=np.int64)
        digest = hashlib.sha256()
        for start in range(0, len(data), 4_194_304):
            part = data[start:start + 4_194_304]
            digest.update(memoryview(part).cast('B'))
            count += np.bincount(part, minlength=len(count))
        tmp = Path(dst + '.counts.npy.tmp')
        with tmp.open('wb') as f:
            np.save(f, count)
        tmp.replace(dst + '.counts.npy')
        publish(Path(dst + '.stats.json'), {'sha256': digest.hexdigest()})
    return name, tokens, documents


def partition(data, jobs, index, count, workers):
    candidates = iter([job for i, job in enumerate(jobs) if i % count == index])
    with ProcessPoolExecutor(workers, initializer=load_tokenizer,
                             initargs=(str(TOKENIZER),)) as pool:
        running = set()
        while True:
            if prefix(jobs) is None:
                while len(running) < workers:
                    job = next(candidates, None)
                    if job is None:
                        break
                    running.add(pool.submit(process, job))
            if not running:
                return
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for task in done:
                print(f'partition={index}', *task.result(), flush=True)


def heldout(root, data):
    source = root / 'input' / HELD_NAME
    dst = data / 'heldout' / 'global10_local9_00000.bin'
    load_tokenizer(str(TOKENIZER))
    name, tokens, documents = process((str(source), str(dst), HELD_SEQS * CONTEXT + 1))
    if tokens < HELD_SEQS * CONTEXT + 1:
        raise RuntimeError('Pinned held-out file does not cover 1024 full sequences')
    file = dict(file=name, source=str(source), tokens=tokens, documents=documents,
                **json.loads(Path(str(dst) + '.stats.json').read_text()))
    publish(data / 'heldout.json', {'files': [file], 'tokens': tokens, 'documents': documents,
                                   'sequences': HELD_SEQS, 'shard': 'global-shard_10_of_10/local-shard_9_of_10'})


def finalize(data, jobs):
    while (selected := prefix(jobs)) is None or not (data / 'heldout.json').exists():
        time.sleep(20)
    counts = sum(np.load(data / 'train' / (f['file'] + '.counts.npy')) for f in selected)
    # Equal groups by vocabulary type among seen non-EOT types, with IDs breaking ties.
    seen = np.flatnonzero(counts > 0)
    seen = seen[seen != EOT]
    order = sorted(seen, key=lambda token: (counts[token], token))
    groups = np.full(len(counts), 3, dtype=np.int64)
    for bucket, ids in enumerate(np.array_split(np.asarray(order), 3)):
        groups[ids] = bucket
    groups[EOT] = 4
    tmp = data / 'target_groups.npy.tmp'
    with tmp.open('wb') as f:
        np.save(f, groups)
    tmp.replace(data / 'target_groups.npy')
    publish(data / 'target_frequency.json', {
        'group_order': ['low', 'mid', 'high', 'unseen', 'document_separator'],
        'counts': counts.tolist(), 'group_type_counts': np.bincount(groups).tolist(),
    })
    tokens = sum(f['tokens'] for f in selected)
    sequences = sum((f['tokens'] - 1) // CONTEXT for f in selected)
    publish(data / 'manifest.json', {
        'tokenizer': 'gpt2', 'tokenizer_backend': 'tokenizers',
        'tokenizer_path': str(TOKENIZER), 'tokenizer_sha256': hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
        'eot_token': EOT, 'dtype': 'uint16', 'context': CONTEXT,
        'source_revision': REVISION, 'document_layout': 'EOT then document tokens',
        'train': {'files': selected, 'tokens': tokens, 'sequences': sequences},
        'heldout': json.loads((data / 'heldout.json').read_text()),
    })
    print(f'Frozen manifest: {tokens:,} materialized training tokens, {sequences:,} sequences', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=['train', 'heldout', 'finalize'])
    parser.add_argument('--partition', type=int, default=0)
    parser.add_argument('--partition-count', type=int, default=3)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    data = args.root / 'input' / 'bins'
    for split in ('train', 'heldout'):
        (data / split).mkdir(parents=True, exist_ok=True)
    if args.mode == 'heldout':
        heldout(args.root, data)
        return
    jobs = list(train_jobs(data))
    if not jobs:
        raise RuntimeError(f'No DCLM files under {RAW}')
    if args.mode == 'train':
        assert 0 <= args.partition < args.partition_count
        partition(data, jobs, args.partition, args.partition_count, args.workers)
    else:
        finalize(data, jobs)


if __name__ == '__main__':
    main()
