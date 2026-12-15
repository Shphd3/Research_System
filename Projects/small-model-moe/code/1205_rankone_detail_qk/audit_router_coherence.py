"""Compare fixed-load Q expert groupings on frozen language-loss gradients."""
import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit_detail_ablation import Replay
from audit_k_common import load_checkpoint, sha
from paired_readout import load_eval

CONTEXT = 2048
LAYERS = (2, 3, 4, 5)
EXPERTS = 4
BASES = ("native", "shared_query")
OBJECTIVES = ("overall", "SAE_D01")
STATS = ("cosine_sum", "inner_sum", "norm_product_sum", "pair_weight")
RANDOMIZATIONS = 32


@contextmanager
def observe(model, layers, remove_leaf):
    originals = {}
    captured = {}
    for layer in layers:
        router = model.layers[layer].self_attn.q_side
        originals[layer] = router.forward

        def forward(x, residual, valid=None, layer=layer, original=router.forward):
            delta, gate, routes, auxiliary = original(x, residual, valid)
            if remove_leaf:
                delta = torch.zeros_like(delta)
            probe = delta.detach().requires_grad_()
            captured[layer] = (x.detach(), probe, routes)
            # Leave the dependence of later expert outputs on earlier layers intact.
            return probe + (delta - delta.detach()), gate, routes, auxiliary

        router.forward = forward
    try:
        yield captured
    finally:
        for layer, original in originals.items():
            model.layers[layer].self_attn.q_side.forward = original


@torch.no_grad()
def output_gradient(hidden, weights, targets):
    """FP32 full-vocabulary CE and hidden gradient, with bounded logit storage."""
    losses = []
    gradients = []
    weights = weights.float()
    with torch.autocast("cuda", enabled=False):
        for x, y in zip(hidden.flatten(0, 1).split(128), targets.flatten().split(128)):
            logits = F.linear(x.float(), weights)
            losses.append(F.cross_entropy(logits, y, reduction="none"))
            scores = logits.softmax(dim=-1)
            rows = torch.arange(y.numel(), device=y.device)
            scores[rows, y] -= 1
            gradients.append(scores @ weights)
    return torch.cat(losses).reshape_as(targets), torch.cat(gradients).reshape_as(hidden)


def gradient_factors(hidden, model, target, tail_weights, captures):
    loss, readout = output_gradient(hidden.detach(), model.output_weight, target)
    deltas = tuple(item[1] for item in captures.values())
    errors = [
        torch.autograd.grad(hidden, deltas, signal.to(hidden.dtype), retain_graph=kind == 0)
        for kind, signal in enumerate((readout, readout * tail_weights.unsqueeze(-1)))
    ]
    return loss.detach(), tuple(dict(zip(captures, errors_for_objective)) for errors_for_objective in errors)


def labels(routes, occurrence, seed):
    """Preserve counts jointly by expert, sequence, position quartile and bin multiplicity."""
    rnd = np.random.default_rng(seed)
    result = np.broadcast_to(routes, (RANDOMIZATIONS + 1, *routes.shape)).copy()
    for side, (actual, count) in enumerate(zip(routes, occurrence)):
        position_bucket = np.arange(actual.size) // (actual.size // 4)
        for quarter in range(4):
            for multiplicity in np.unique(count):
                members = np.flatnonzero((position_bucket == quarter) & (count == multiplicity))
                if not members.size:
                    continue
                selected = actual[members]
                scrambled = rnd.permuted(np.tile(selected, (RANDOMIZATIONS, 1)), axis=1)
                expected = (selected[:, None] == np.arange(EXPERTS)).sum(0)
                observed = (scrambled[..., None] == np.arange(EXPERTS)).sum(1)
                assert np.all(observed == expected)
                result[1:, side, members] = scrambled
    return torch.as_tensor(result, dtype=torch.long, device="cuda")


@torch.no_grad()
def consistency(x, error, groups, weights):
    """Dot products of outer-product gradients without materializing those gradients."""
    x, error = x.float(), error.float()
    assert torch.isfinite(error).all()
    norms = x.norm(dim=-1) * error.norm(dim=-1)
    cosines = (F.normalize(x[0], dim=-1) @ F.normalize(x[1], dim=-1).T)
    cosines.mul_(F.normalize(error[0], dim=-1) @ F.normalize(error[1], dim=-1).T)
    membership = F.one_hot(groups, num_classes=EXPERTS).float()
    membership = membership * weights[None, :, :, None]
    a, b = (side.transpose(1, 2).reshape(-1, CONTEXT) for side in membership.unbind(dim=1))
    a_norm, b_norm = a * norms[0], b * norms[1]
    denominator = a.sum(dim=1) * b.sum(dim=1)
    energy_denominator = a_norm.sum(dim=1) * b_norm.sum(dim=1)
    cosine_sum = (a * (b @ cosines.T)).sum(dim=1)
    inner_sum = (a_norm * (b_norm @ cosines.T)).sum(dim=1)
    values = torch.stack((cosine_sum, inner_sum, energy_denominator, denominator), dim=-1)
    return values.reshape(RANDOMIZATIONS + 1, EXPERTS, len(STATS)).double().cpu().numpy()


def ratio(array, top, bottom):
    denominator = array[..., bottom]
    return np.divide(array[..., top], denominator, out=np.full_like(denominator, np.nan),
                     where=denominator > 0)


def summarize(pairs):
    rng = np.random.default_rng(71)
    n = len(pairs)
    bootstrap = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    point = pairs.sum(axis=0)
    resampled = (bootstrap @ pairs.reshape(n, -1)).reshape(2000, *point.shape)
    outputs = []
    for basis, basis_name in enumerate(BASES):
        for layer, layer_id in enumerate(LAYERS):
            for objective, objective_name in enumerate(OBJECTIVES):
                raw = point[basis, layer, objective]
                draws = resampled[:, basis, layer, objective]
                for expert in ("all", *range(EXPERTS)):
                    array = raw.sum(axis=-2) if expert == "all" else raw[:, expert]
                    boot = draws.sum(axis=-2) if expert == "all" else draws[:, :, expert]
                    if array[0, 3] == 0:
                        continue
                    for metric, k, d in (("cosine", 0, 3), ("norm_weighted_cosine", 1, 2)):
                        observed = ratio(array, k, d)
                        sampled = ratio(boot, k, d)
                        random = observed[1:].mean()
                        interval = np.nanquantile(sampled[:, 0] - sampled[:, 1:].mean(axis=1), [.025, .975])
                        outputs.append(dict(basis=basis_name, layer=layer_id, loss=objective_name,
                            expert=expert, metric=metric, actual=float(observed[0]), random=float(random),
                            delta=float(observed[0]-random), ci95_low=float(interval[0]),
                            ci95_high=float(interval[1]), pair_weight=int(array[0, 3])))
    return outputs


def check_outer_product():
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(2, 4, generator=rng, dtype=torch.float64)
    e = torch.randn(2, 5, generator=rng, dtype=torch.float64)
    w = torch.randn(5, 4, generator=rng, dtype=torch.float64, requires_grad=True)
    values = (F.linear(x, w) * e).sum(dim=1)
    explicit = torch.stack([torch.autograd.grad(v, w, retain_graph=True)[0].flatten() for v in values])
    expected = F.cosine_similarity(x[:1], x[1:]) * F.cosine_similarity(e[:1], e[1:])
    torch.testing.assert_close(F.cosine_similarity(explicit[:1], explicit[1:]), expected)


def run(args):
    check_outer_product()
    torch.backends.cuda.matmul.allow_tf32 = False
    model, cfg, _, digest = load_checkpoint(args.config, args.checkpoint, args.out)
    model.requires_grad_(False)
    assert tuple(model.detail_layers) == LAYERS
    raw, sparse, bins = load_eval(cfg)
    bin_counts = np.load(args.baseline)["counts"]
    chosen = np.random.default_rng(8803).choice(1024, size=(args.pairs, 2), replace=False)
    data = np.empty((args.pairs, len(BASES), len(LAYERS), len(OBJECTIVES),
                     RANDOMIZATIONS + 1, EXPERTS, len(STATS)))
    loads = np.zeros((args.pairs, len(LAYERS), len(OBJECTIVES), EXPERTS), dtype=np.int64)
    ce_observations = np.zeros((args.pairs, len(BASES), len(LAYERS), len(OBJECTIVES)))
    for pair, seq in enumerate(chosen):
        indices = seq[:, None] * CONTEXT + np.arange(CONTEXT)
        occurrence = ((bins[sparse["indices"][indices].long().numpy()] == 0)
                      & (sparse["values"][indices].float().numpy() > 0)).sum(-1)
        np.testing.assert_array_equal(occurrence.sum(-1), bin_counts[seq, 1])
        targets = torch.as_tensor(raw[indices + 1], device="cuda")
        inputs = torch.as_tensor(raw[indices], device="cuda")
        tail = torch.as_tensor(occurrence, device="cuda", dtype=torch.float32)
        scopes = (torch.ones_like(tail), tail)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            replay = Replay(model, inputs)
        with torch.autocast("cuda", torch.bfloat16), observe(model, LAYERS, False) as captured:
            hidden = model.forward_features(inputs)[1]
        torch.testing.assert_close(hidden.detach(), replay.clean, atol=0, rtol=0)
        loss, deviations = gradient_factors(hidden, model, targets, tail, captured)
        groups = {}
        for i, layer in enumerate(LAYERS):
            x, _, routes = captured[layer]
            groups[layer] = labels(routes.cpu().numpy(), occurrence, [319, pair, layer])
            for j, weights in enumerate(scopes):
                loads[pair, i, j] = (F.one_hot(routes, EXPERTS) * weights.unsqueeze(-1)).sum((0, 1)).long().cpu().numpy()
                ce_observations[pair, 0, i, j] = float((loss * weights).sum())
                data[pair, 0, i, j] = consistency(x, deviations[j][layer], groups[layer], weights)
        del hidden, deviations, captured
        for i, layer in enumerate(LAYERS):
            with torch.autocast("cuda", torch.bfloat16), observe(model, (layer,), True) as captured:
                stage = replay.prefix[layer]
                for block in model.layers[layer:]:
                    stage = replay.block(block, stage)
                hidden = model.norm(stage)
            loss, deviations = gradient_factors(hidden, model, targets, tail, captured)
            x, _, routes = captured[layer]
            assert torch.equal(routes, groups[layer][0])
            for j, weights in enumerate(scopes):
                ce_observations[pair, 1, i, j] = float((loss * weights).sum())
                data[pair, 1, i, j] = consistency(x, deviations[j][layer], groups[layer], weights)
            del hidden, stage, deviations, captured
        np.testing.assert_array_equal(data[pair, ..., 3], np.broadcast_to(data[pair, ..., :1, :, 3], data[pair, ..., 3].shape))
        if pair == 0 or (pair + 1) % 8 == 0:
            print(f"{pair+1}/{args.pairs} sequence pairs | peak GiB {torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
    assert np.isfinite(data).all()
    results = summarize(data)
    np.savez_compressed(args.out/"pair_statistics.npz", data=data, sequence_pairs=chosen, loads=loads,
                        ce_sums=ce_observations, stats=STATS)
    with (args.out/"coherence.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    totals = loads.sum(0)
    receipt = dict(status="PASS", checkpoint_sha256=digest, eval_sha256=sha(cfg["evaluation"]["token_file"]),
                   script_sha256=sha(Path(__file__)), pairs=args.pairs, tokens=int(totals[0, 0].sum()),
                   low_sae_occurrences=int(totals[0, 1].sum()), randomizations=RANDOMIZATIONS, bootstrap=2000,
                   gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated()/2**30,
                   objective=OBJECTIVES, bases=BASES, counts=totals.tolist(),
                   diagnostic_nll=(ce_observations.sum(0)/totals.sum(-1)[None]).tolist())
    (args.out/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    for row in results:
        if row["expert"] == "all":
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "out", "baseline"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--pairs", type=int, default=128)
    args = p.parse_args()
    if not 2 <= args.pairs <= 512:
        p.error("--pairs must be between 2 and 512")
    run(args)
