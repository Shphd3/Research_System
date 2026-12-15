"""Read out ProofWriter operations and exact distance-matched edges at every layer."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from analyze import BASE, SEED, ridge_predict, sha256, write_rows
from native import NativeForward, load_model


ROUNDS = Path(__file__).resolve().parents[1] / 'round1_long_range'
sys.path.insert(0, str(ROUNDS))
from representation_analysis import Panel, match_edges, relation_rows, report_ratio
from run_frozen_panel import step_spans


@torch.inference_mode()
def run(args):
    manifest = json.loads((args.panel.parent / 'manifest.json').read_text())
    assert sha256(args.panel) == manifest['panel_sha256']
    docs = [json.loads(line) for line in args.panel.read_text().splitlines()]
    panel = Panel.read(args.panel)
    rng = np.random.default_rng(SEED)
    tokenizer = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
    model, implementation = load_model(args.model)
    layers = [[] for _ in range(model.config.num_hidden_layers + 1)]
    starts, ends = [], []
    with NativeForward(model, implementation, capture_hidden=True, capture_qkv=False) as reader:
        for start in range(0, len(docs), args.batch):
            documents = docs[start:start + args.batch]
            encoded = [tokenizer.encode(doc['text'], add_special_tokens=False) for doc in documents]
            length = max(len(x.ids) for x in encoded)
            ids = torch.tensor([x.ids + [model.config.eos_token_id] * (length - len(x.ids))
                                for x in encoded], device='cuda')
            weights = []
            for doc, enc in zip(documents, encoded):
                spans, pools = step_spans(doc, enc.offsets)
                starts.extend(spans[0])
                ends.extend(spans[1])
                w = np.zeros((len(pools), length), dtype=np.float32)
                for j, (tokens, _) in enumerate(pools):
                    w[j, tokens] = 1 / len(tokens)
                weights.append(torch.tensor(w, device='cuda'))
            reader.forward(ids)
            for layer, hidden in reader.hidden.items():
                layers[layer].extend((weight @ h.float()).cpu().numpy() for weight, h in zip(weights, hidden))

    edges, gap, matches, _ = match_edges(panel, np.array(starts), np.array(ends))
    picked, negative = matches['exact']
    positive = edges[picked]
    edge_fit = panel.discovery[positive[:, 1]]
    edge_family = panel.families[positive[:, 1]]
    operation_idx = panel.state_rows
    operation_fit = panel.discovery[operation_idx]
    known = np.unique(panel.operations[operation_idx][operation_fit])
    operation_idx = operation_idx[np.isin(panel.operations[operation_idx], known)]
    operation_fit = panel.discovery[operation_idx]
    operation_label = np.searchsorted(known, panel.operations[operation_idx])
    table = []
    for layer, values in enumerate(layers):
        values = np.concatenate(values)
        assert len(values) == len(panel.texts)
        pos = relation_rows(values, positive)
        neg = relation_rows(values, negative)
        target = np.tile(np.arange(2), (len(pos), 1)).flatten()
        fit = np.repeat(edge_fit, 2)
        input_rows = np.stack((pos, neg), axis=1).reshape(len(target), -1)
        prediction = ridge_predict(input_rows[fit], target[fit], input_rows[~fit], 2)
        correct = (prediction == target[~fit]).reshape(-1, 2).mean(axis=1)
        mean, lo, hi, _, _ = report_ratio(correct, edge_family[~edge_fit], rng, 2000)
        operation = values[operation_idx]
        prediction = ridge_predict(operation[operation_fit], operation_label[operation_fit],
                                   operation[~operation_fit], len(known))
        accuracy = np.mean([np.mean(prediction[operation_label[~operation_fit] == a] == a)
                            for a in np.unique(operation_label[~operation_fit])])
        table.append(dict(state=layer, fit_edge_pairs=int(edge_fit.sum()), test_edge_pairs=int((~edge_fit).sum()),
                          test_families=len(np.unique(edge_family[~edge_fit])), edge_bacc=float(mean),
                          edge_lo=float(lo), edge_hi=float(hi), fit_steps=int(operation_fit.sum()),
                          test_steps=int((~operation_fit).sum()), operation_bacc=float(accuracy)))
    write_rows(args.output / 'proofwriter_by_layer.csv', table)
    write_rows(args.output / 'proofwriter_pairs.csv', [dict(
        document=panel.ids[a][0], family=edge_family[i], fit=bool(edge_fit[i]), distance=int(gap[picked[i]]),
        pos_source=panel.ids[a][1], pos_target=panel.ids[b][1],
        neg_source=panel.ids[c][1], neg_target=panel.ids[d][1],
    ) for i, ((a, b), (c, d)) in enumerate(zip(positive, negative))])
    info = dict(asset='round1_proofwriter_panel_150_v1', panel_sha256=manifest['panel_sha256'],
                documents=len(docs), checkpoint=str(args.model), layers=len(layers),
                device=torch.cuda.get_device_name(), operations=known.tolist())
    (args.output / 'proofwriter_receipt.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=BASE)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
