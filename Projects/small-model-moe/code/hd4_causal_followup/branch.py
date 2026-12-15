"""Read-only native BF16 branch interventions on the registered 96 EVAL sequences."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hd4_lifecycle"))
from analyze import base_inputs, draws, ratio, summary, tokenizer_groups, weighted, write_csv
from inputs import DATA, SEQ, chosen, write_npz
from probe import load, logits, run_model
from inventory import Q

EXEC = Path("/data/250010109/MoE_Router/experiments")
PRIOR = EXEC / "1130_hd4_oracle_decay"
OUT = EXEC / "1130_hd4_causal_followup"
BUDGETS = (500_000_000, 1_000_000_000, 3_000_000_000)
BRANCH = ("root", "parent_1", "parent_2", "parent_3", "leaf")
LEVELS = (2, 4, 8, 16)


def ce(net, hidden, targets):
    batch, length, dim = hidden.shape
    targets = targets.expand(batch, -1).flatten()
    parts = [F.cross_entropy(logits(net, h), y, reduction="none")
             for h, y in zip(hidden.reshape(-1, dim).split(256), targets.split(256))]
    return torch.cat(parts).reshape(batch, length).cpu().numpy()


def expert_values(moe, x, key, depth):
    width = LEVELS[depth]
    start = sum(LEVELS[:depth])
    order = key.argsort(stable=True)
    parts = x[order].split(torch.bincount(key, minlength=width).tolist())
    y = torch.cat([expert(part) for expert, part in zip(moe.experts[start:start + width], parts)])
    return torch.empty_like(y).index_copy_(0, order, y).float()


def normalized_sibling(sibling, leaf):
    denominator = sibling.norm(dim=-1, keepdim=True)
    desired = leaf.norm(dim=-1, keepdim=True)
    if torch.any((denominator == 0) & (desired > 0)):
        raise ValueError("Cannot energy-match an exactly zero sibling against a nonzero leaf")
    swap = sibling * (desired / denominator.clamp_min(1e-20))
    return swap, float((swap.norm(dim=-1, keepdim=True) - desired).abs().max())


def deep(net, x, routes, start, pos, valid):
    for layer in range(start, 8):
        path = routes[layer - 4].expand(x.shape[0], -1, -1).reshape(-1, 4)
        x, _ = net.blocks[layer](x, pos.expand(x.shape[0], -1), valid.expand(x.shape[0], -1).flatten(),
                                 layer-4, path, None, None, None, None, False, 0., None)
    return net.norm(x)


@torch.inference_mode()
def capture(row, args):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    seq, _ = chosen("EVAL")
    truth = np.load(DATA / "EVAL_tokens.npy", mmap_mode="r")
    net = load(row)
    from tree import route_deltas
    with np.load(args.prior / "teacher_EVAL_probe.npz") as p:
        np.testing.assert_array_equal(p["seq_ids"], seq)
        votes = p["votes"][..., :15].copy()
    with np.load(args.prior / f"{Q}_{BUDGETS[0]}_EVAL.npz") as p:
        np.testing.assert_array_equal(p["seq_ids"], seq)
        frozen = np.stack([p[f"L{i}_ids"] for i in range(4, 8)], axis=1)

    pos = torch.arange(SEQ, device="cuda")[None, :]
    valid = torch.ones_like(pos, dtype=torch.bool)
    result = {}
    replay_max = 0.0
    energy_max = 0.0
    branch_max = 0.0
    path_changes = []
    for j, serial in enumerate(seq):
        k = int(serial) * SEQ
        x = torch.as_tensor(truth[k:k+SEQ].copy(), device="cuda", dtype=torch.long)[None]
        y = torch.as_tensor(truth[k+1:k+SEQ+1].copy(), device="cuda", dtype=torch.long)[None]
        delta = torch.as_tensor(votes[j], device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            native = run_model(net, Q, x, delta)
            native_loss = ce(net, native, y)[0]
            native_routes = [route_deltas(delta, net.blocks[i].moe.load_bias)[None] for i in range(4,8)]
            old_routes = torch.as_tensor(frozen[j], device="cuda", dtype=torch.long)[:, None]
            path_changes.append((old_routes[..., -1] != torch.stack(native_routes)[..., -1]).cpu().numpy()[:,0])
            h = net.embed(x)
            for i in range(4):
                h = net.blocks[i](h, pos, None, valid)
            if row["tokens"] == BUDGETS[-1]:
                frozen_loss = ce(net, deep(net, h, old_routes, 4, pos, valid), y)[0]
                result.setdefault("all_frozen_500m_route", []).append(frozen_loss)
                used = list(native_routes)
                used[-1] = old_routes[-1]
                last_only = ce(net, deep(net, h, used, 4, pos, valid), y)[0]
                result.setdefault("L7_frozen_500m_route", []).append(last_only)
            for layer in range(4, 8):
                b = net.blocks[layer]
                path = native_routes[layer - 4][0]
                residual = h + b.attn(b.norm1(h), pos, None)
                inp = b.norm2(residual).flatten(0, 1)
                base = b.moe(inp[None], path, valid.flatten())
                by_branch = [b.moe.root(inp).float()]
                by_branch.extend(expert_values(b.moe, inp, path[:, d], d) for d in range(4))
                summed = sum(by_branch)
                branch_max = max(branch_max, float((base[0] - summed).abs().max()))
                h = residual + base
                sibling = expert_values(b.moe, inp, path[:, -1] ^ 1, 3)
                swap, max_err = normalized_sibling(sibling, by_branch[-1])
                energy_max = max(energy_max, max_err)
                variants = torch.cat([h-v[None] for v in by_branch] + [h+(swap-by_branch[-1])[None]], dim=0)
                loss = ce(net, deep(net, variants, native_routes, layer+1, pos, valid), y)
                for name, values in zip([*BRANCH, "sibling_swap_equal_energy"], loss):
                    result.setdefault(f"L{layer}_{name}", []).append(values)
            explicit_loss = ce(net, net.norm(h), y)[0]
        replay_max = max(replay_max, float(np.max(np.abs(explicit_loss-native_loss))))
        result.setdefault("native", []).append(native_loss)
        if j % 16 == 0:
            print(row["tokens"], j+1, len(seq), flush=True)
    if replay_max > 0.003 or branch_max > 1e-4:
        raise ValueError(f"Replay failed native parity: NLL {replay_max}, branch write {branch_max}")
    with np.load(args.prior / f"{Q}_{row['tokens']}_EVAL.npz") as p:
        historical_gap = abs(float(np.mean(result["native"])) - float(p["loss"].mean()))
    if historical_gap > 0.002:
        raise ValueError(f"Disagreement with archived native probe: {historical_gap}")
    write_npz(args.out / f"branch_{row['tokens']}.npz", **result, seq_ids=seq,
              leaf_path_changed=np.asarray(path_changes), max_native_ce_gap=replay_max,
              max_branch_sum_gap=branch_max, max_swap_norm_gap=energy_max,
              archive_mean_gap=historical_gap)


def aggregate(args):
    seq, _ = chosen("EVAL")
    targets, bins, rarity = base_inputs()
    strata = {"overall": np.ones((len(seq),SEQ), dtype=bool),
              "E16_low": bins[seq, :, :3].sum(2), "E16_high": bins[seq, :, 7:].sum(2),
              "rare_content": tokenizer_groups(targets[seq],rarity[seq])["rare_content_proxy"]}
    strata.update({f"E16_D{i+1:02d}": bins[seq, :, i] for i in range(10)})
    w = draws(len(seq))
    results = []
    measures = {}
    for tokens in BUDGETS:
        path = args.out / f"branch_{tokens}.npz"
        if not path.is_file():
            continue
        with np.load(path) as p:
            np.testing.assert_array_equal(p["seq_ids"], seq)
            nat = p["native"]
            interventions = [k for k in p.files if k.startswith("L") or k.startswith("all_")]
            for sl, m in strata.items():
                def emit(metric, name, value):
                    results.append(dict(tokens=tokens, stratum=sl, metric=metric, intervention=name,
                                        support=int(m.sum()), sequences=len(seq), **summary(value)))
                    measures[tokens,sl,metric,name] = value
                emit("native_nll", "native", weighted(w, nat, m))
                for key in interventions:
                    emit("delta_nll", key, weighted(w, p[key]-nat, m))
                for layer in range(4,8):
                    root = measures[tokens,sl,"delta_nll",f"L{layer}_root"]
                    leaf = measures[tokens,sl,"delta_nll",f"L{layer}_leaf"]
                    if np.quantile(root[1:], .025)>0:
                        emit("leaf_over_root", f"L{layer}", ratio(leaf, root))
                    path_changed = p["leaf_path_changed"][:,layer-4]
                    emit("fraction_leaf_path_changed_vs_500m", f"L{layer}", weighted(w,path_changed,m))
    for (t, sl, metric, arm), last in list(measures.items()):
        first = measures.get((BUDGETS[0], sl, metric, arm))
        if t == BUDGETS[-1] and first is not None:
            results.append(dict(tokens=t, stratum=sl, metric=f"change_500m_to_3b_{metric}",
                                intervention=arm, support=int(strata[sl].sum()),
                                sequences=len(seq), **summary(last-first)))
    if results:
        write_csv(args.out / "branch_causal_interventions.csv", results)


def main():
    p = ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--prior", type=Path, default=PRIOR)
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--tokens", type=int, choices=BUDGETS)
    args = p.parse_args()
    if args.aggregate:
        aggregate(args)
        return
    rows = json.loads((args.prior / "checkpoints.json").read_text())
    row = next(x for x in rows if x["model"] == Q and x["tokens"] == args.tokens)
    capture(row, args)


if __name__ == "__main__":
    main()
