"""Construct independent, paired DCLM document panels with native tokenizers."""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


BASE = Path('/data/250010109/MoE_Router/experiments')
OUT = BASE / '1204_attention_cluster_hypothesis'
GPU_LOCK = Path('/tmp/rs_1204_attention_cluster_mig.lock')
OLD = BASE / '1203_qwen_representation_hypothesis' / 'scale_8192'
RAW = BASE / '1126_qwen_dclm_tree'
MODEL3 = Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official')
MODEL35 = BASE / '1127_hier_teacher_50b/runtime/model'
SPLITS = {'sae_fit': 12288, 'sae_dev': 4096, 'build': 16384, 'replicate': 4096,
          'fresh': 16384}
LENGTH = 64
SEED = 120415


def key(ids):
    return hashlib.sha256(np.asarray(ids[:LENGTH], dtype='<i4').tobytes()).hexdigest()


def main():
    from tokenizers import Tokenizer
    import zstandard

    OUT.mkdir(exist_ok=True)
    rows = [json.loads(s) for s in (RAW / 'docs.jsonl').read_text().splitlines()]
    old = json.loads((OLD / 'extraction_manifest.json').read_text())['splits']
    previous = [row for split in old.values() for row in split]
    used = {r['doc'] for r in previous}
    text_keys = {r['text_sha256'] for r in previous}
    keys = [{r[f'{arm}_prefix_sha256'] for r in previous} for arm in ('qwen3','qwen35')]
    picks = [int(i) for i in np.random.default_rng(SEED).permutation(len(rows))
             if i not in used and rows[i][2] > LENGTH]
    picks = picks[:min(len(picks), sum(SPLITS.values()) + 14000)]
    sources = [Path(s) for s in json.loads((RAW / 'sources.json').read_text())]
    wanted = [{} for _ in sources]
    for doc in picks:
        source, line = rows[doc][:2]
        wanted[source][line] = doc
    tokenizer = [Tokenizer.from_file(str(p / 'tokenizer.json')) for p in (MODEL3, MODEL35)]
    for t in tokenizer:
        t.enable_truncation(max_length=LENGTH+1)
    old_ids = np.load(RAW / 'tokens.npy', mmap_mode='r')
    accepted = {}
    for source, lines in zip(sources, wanted):
        chunk, ids = [], []
        limit = max(lines)
        def add():
            encoded = [t.encode_batch(chunk, add_special_tokens=False) for t in tokenizer]
            for doc, text, a, b in zip(ids, chunk, *encoded):
                if len(a.ids) != LENGTH+1 or len(b.ids) != LENGTH+1:
                    continue
                assert np.array_equal(old_ids[doc, :LENGTH], b.ids[:LENGTH]), doc
                accepted[doc] = (a.ids,b.ids,hashlib.sha256(text.encode()).hexdigest())
            chunk.clear()
            ids.clear()
        with source.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as z:
            for line, payload in enumerate(io.BufferedReader(z)):
                if line in lines:
                    ids.append(lines[line])
                    chunk.append(json.loads(payload)['text'])
                    if len(ids) >= 1024:
                        add()
                if line >= limit:
                    break
        if ids:
            add()
        print(source.name, len(lines), 'matched candidates', len(accepted), flush=True)
    remaining = iter(picks)
    log = []
    for split, n in SPLITS.items():
        docs, native3, native35 = [], [], []
        for doc in remaining:
            if doc not in accepted:
                continue
            a, b, text = accepted[doc]
            k3, k35 = key(a), key(b)
            if text in text_keys or k3 in keys[0] or k35 in keys[1]:
                continue
            text_keys.add(text)
            keys[0].add(k3)
            keys[1].add(k35)
            log.append(dict(split=split,position=len(docs),doc=doc,source=rows[doc][0],
                            raw_line=rows[doc][1],text_sha256=text,qwen3_sha256=k3,qwen35_sha256=k35))
            docs.append(doc)
            native3.append(a)
            native35.append(b)
            if len(docs)==n:
                break
        assert len(docs)==n, (split,len(docs),n)
        file=OUT / f'input_{split}.npz'
        temp=file.with_suffix('.tmp.npz')
        np.savez(temp,docs=docs,qwen3=np.asarray(native3,dtype=np.int32),qwen35=np.asarray(native35,dtype=np.int32))
        temp.replace(file)
        print(split, len(docs), flush=True)
    with (OUT / 'documents.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    (OUT/'panel.json').write_text(json.dumps(dict(seed=SEED,splits=SPLITS,tokens=LENGTH,
       ids_include_one_extra_target=True, previous_excluded=len(used),
       sources=[str(p) for p in sources], source_index=str(RAW/'docs.jsonl')),indent=2)+'\n')


if __name__ == '__main__':
    main()
