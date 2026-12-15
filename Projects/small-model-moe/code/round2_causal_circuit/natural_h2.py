"""Extract nonfirst residuals and replicate the local reuse/novelty comparison."""
import argparse
import gc

import numpy as np
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
import torch

from proof_cases import BASE, OUT, content, save_csv, save_jsonl
from frozen import Replay
from run_frozen_panel import step_spans
from representation_analysis import Panel, assignment, path_indices, path_metrics, relation_rows, report_ratio


@torch.inference_mode()
def extract(name):
    replay = Replay(name)
    docs = content(OUT / 'openthoughts90.jsonl')
    ix = 13 if name == 'qwen06' else 11
    vectors, fit, starts, ends = [], [], [], []
    captured = []

    def hook(module, args, output):
        captured.append(output.detach()[0].float())

    with replay.decoder.layers[ix].register_forward_hook(hook):
        for i, doc in enumerate(docs):
            enc = replay.encode(doc['text'])
            (start, end), pools = step_spans(doc, enc.offsets)
            replay.decoder(input_ids=torch.tensor([enc.ids], device='cuda'), use_cache=False)
            x = captured.pop()
            vectors.extend(torch.stack([x[[t for t in pool if t > 0]].mean(0)
                                        for pool, _ in pools]).cpu().numpy())
            starts.extend(start.tolist())
            ends.extend(end.tolist())
            if doc['split'] == 'discovery':
                stride = max(1, x.shape[0] // 256)
                fit.extend(x[1::stride].cpu().numpy())
            if i % 5 == 4:
                print(name, i+1, len(docs), flush=True)
    np.savez_compressed(OUT / f'openthoughts90_{name}_layer{ix}.npz', vectors=vectors,
                        pca_fit=fit, start=starts, end=ends, layer=ix)
    del replay
    gc.collect()
    torch.cuda.empty_cache()


def analyze():
    panel = Panel.read(OUT / 'openthoughts90.jsonl')
    edges = panel.edges
    reports = []
    examples = []
    with threadpool_limits(limits=4):
        for file in sorted(OUT.glob('openthoughts90_*_layer*.npz')):
            src = np.load(file)
            model = file.stem.split('_')[1]
            rng = np.random.default_rng(2204)
            fit = src['pca_fit']
            center = fit.mean(0)
            _, _, pp = randomized_svd(fit - center, n_components=16, n_oversamples=24,
                                       n_iter=7, random_state=2301)
            gap = src['start'][edges[:, 1]] - src['end'][edges[:, 0]] + 1
            states_ = panel.state_rows
            for condition in ('raw', 'minus_top_16'):
                v = src['vectors'].copy()
                if condition != 'raw':
                    v -= center
                    v -= (v @ pp.T) @ pp
                for domain in ('all', 'math', 'science', 'code'):
                    state_families = panel.families[states_]
                    state_discovery = panel.discovery[states_]
                    which = np.ones(len(states_), dtype=bool) if domain == 'all' else panel.domains[states_] == domain
                    states = states_[which]
                    state_families = state_families[which]
                    state_discovery = state_discovery[which]
                    selected = np.ones(len(edges), dtype=bool) if domain == 'all' else panel.domains[edges[:,1]] == domain
                    es = edges[selected]
                    gs = gap[selected]
                    ds = panel.discovery[es[:,1]]
                    fs = panel.families[es[:,1]]
                    if not state_discovery.any() or not (~state_discovery).any() or not ds.any():
                        continue

                    def add(key, stats, **fields):
                        est, low, high, n, n_family = stats
                        reports.append(dict(model=model, layer=int(src['layer']), condition=condition,
                                            domain=domain, metric=key, mean=est, ci_low=low,
                                            ci_high=high, n=n, families=n_family, **fields))
                    nodes = assignment(v[states], state_discovery, state_families, 778)
                    add('state_reuse', report_ratio(nodes[~state_discovery] >= 0,
                                                    state_families[~state_discovery], rng, 1000))
                    labels = assignment(relation_rows(v, es), ds, fs, 874)
                    path_metrics(labels, es, gs, path_indices(es), panel, 300, rng, 1000, add)
                    if domain == 'all' and condition == 'minus_top_16':
                        choices = np.flatnonzero((labels >= 0) & ~ds)
                        for index in choices[:12]:
                            matches = np.flatnonzero((labels == labels[index]) & ds)
                            for match in matches[:1]:
                                s, t = es[index]
                                so, to = es[match]
                                examples.append(dict(model=model, cluster=int(labels[index]),
                                                     heldout_ids=[panel.ids[s], panel.ids[t]],
                                                     discovery_ids=[panel.ids[so], panel.ids[to]],
                                                     heldout_text=[panel.texts[s], panel.texts[t]],
                                                     discovery_text=[panel.texts[so], panel.texts[to]]))
    save_csv(OUT / 'openthoughts_h2.csv', reports)
    save_jsonl(OUT / 'openthoughts_h2_examples.jsonl', examples)


def main():
    opts = argparse.ArgumentParser()
    opts.add_argument('stage', choices=[*BASE, 'analyze'])
    args = opts.parse_args()
    analyze() if args.stage == 'analyze' else extract(args.stage)


if __name__ == '__main__':
    main()
