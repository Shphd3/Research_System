"""Compare native training and frozen EVAL at the current HD4 follow-up snapshot."""
from argparse import ArgumentParser
from datetime import datetime, timezone, timedelta
from itertools import combinations
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hd4_lifecycle"))
from analyze import base_inputs, draws, point_cache, summary, weighted, write_csv
from inputs import EXP, TOK_SHA

FOLLOWUP = EXP / "1130_hd4_causal_followup"
A0_REFERENCE = EXP / "1125_sd_moe/runs-14-2x2/A0"
A0_500M = EXP / "1127_qwen_hd4_oracle/references/A0"
A0_TRAIN = EXP / "20261031_dense_order_aligned_moe_baseline/runs/formal"
ORACLE = EXP / "1127_qwen_hd4_oracle/runs/formal/Qwen-HD4-Oracle"
SHUFFLED = FOLLOWUP / "runs/formal/Qwen-HD4-Oracle"
HANDOFF = FOLLOWUP / "runs/handoff"
A, O, S, H = "A0", "HD4-Oracle", "ShuffledLeaf", "500M Handoff"
COLORS = {A: "#176796", O: "#C14925", S: "#7952A0", H: "#147D61"}
CORE = ("overall", "E16_low", "E16_middle", "E16_high")
WINDOW = 50 * 262_144
NEARBY = {62_652_416: 65_536_000, 250_000_000: 262_144_000}


def eval_files(directory):
    files = {}
    for path in sorted(directory.glob("eval_*.json")):
        info = json.loads(path.read_text())
        if info.get("eval_token_sha256") != TOK_SHA:
            continue
        # The old A0 500M metadata records npos under its JSON schema.
        npos = info.get("positions", info.get("n_positions", 1024 * 2048))
        if info.get("partition", "EVAL") != "EVAL" or npos != 1024 * 2048:
            continue
        positions = path.with_name(path.name.replace("eval_", "positions_")).with_suffix(".npz")
        if positions.is_file():
            files[int(info["tokens"])] = positions
    return files


def train_log(path, maximum=None):
    samples = {}
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            tokens = int(row.get("tokens", row.get("tokens_seen")))
            if maximum is not None and tokens > maximum:
                break
            value = float(row.get("lm_loss", row.get("loss")))
            if not np.isfinite(value):
                raise ValueError(f"Non-finite training loss: {path} at {tokens}")
            samples[tokens] = (value, row)
    return samples


def smooth_at(history, at, origin=0):
    """Integrate the log over the same trailing count of prediction tokens."""
    budgets = np.array(sorted(history), dtype=np.int64)
    edges = np.r_[origin, budgets]
    losses = np.array([history[t][0] for t in budgets])
    integral = np.r_[0., (losses * np.diff(edges)).cumsum()]
    return (np.interp(at, edges, integral) - np.interp(at - WINDOW, edges, integral)) / WINDOW


def evaluate(files):
    _, bin_weights, _ = base_inputs()
    mask = {"overall": np.ones(bin_weights.shape[:2], dtype=bool)}
    mask.update({group: bin_weights[:, :, start:stop].sum(2) for group, start, stop in (
        ("E16_low", 0, 3), ("E16_middle", 3, 7), ("E16_high", 7, 10))})
    mask.update({f"E16_D{i+1:02d}": bin_weights[:, :, i] for i in range(10)})
    w = draws(1024)
    measurements = {}
    for model, checkpoints in files.items():
        for tokens, path in checkpoints.items():
            loss = point_cache(path)
            measurements[model, tokens] = {group: weighted(w, loss, weights)
                                           for group, weights in mask.items()}
    return measurements, {k: int(v.sum()) for k, v in mask.items()}


def make_eval_rows(files, results, supports):
    rows, differences = [], []
    for (model, tokens), groups in results.items():
        for group, value in groups.items():
            rows.append(dict(model=model, tokens=tokens, stratum=group, support=supports[group],
                             sequence_count=1024, **summary(value), source=str(files[model][tokens])))
    for reference, model in combinations(files, 2):
        for tokens in sorted(files[model]):
            ref_tokens = tokens if tokens in files[reference] else (
                NEARBY.get(tokens) if reference == A else None)
            if ref_tokens not in files[reference]:
                continue
            for group, value in results[model, tokens].items():
                difference = value - results[reference, ref_tokens][group]
                differences.append(dict(model=model, reference=reference, tokens=tokens,
                    reference_tokens=ref_tokens, alignment="exact_budget" if tokens == ref_tokens else "nearby_budget",
                    stratum=group, support=supports[group], sequence_count=1024, **summary(difference)))
    return rows, differences


def crossings(budgets, losses, target):
    """First observed crossing, then interpolate within adjacent measured budgets."""
    qualifies = losses <= target[None, :]
    seen = qualifies.any(axis=0)
    j = qualifies.argmax(axis=0)
    valid = seen & (j > 0)
    column = np.flatnonzero(valid)
    right = j[valid]
    start, end = losses[right-1, column], losses[right, column]
    fraction = (start-target[column])/(start-end)
    lo, hi = budgets[right-1], budgets[right]
    est = np.full(len(target), np.nan)
    est[valid] = np.exp(np.log(lo) + fraction*(np.log(hi)-np.log(lo)))
    linear = np.full(len(target), np.nan)
    linear[valid] = lo + fraction*(hi-lo)
    if not seen[0]:
        return "not_reached", int(budgets[-1]), None, est, linear
    if j[0] == 0:
        return "reached_at_first_checkpoint", None, int(budgets[0]), est, linear
    return "bracketed", int(budgets[j[0]-1]), int(budgets[j[0]]), est, linear


def efficiency(files, values):
    rows = []
    comparisons = [(O, A), (S, A), (S, O), (O, S), (H, A), (H, O)]
    for model, reference in comparisons:
        budgets = np.array(sorted(files[reference]))
        if not budgets.size:
            continue
        for tokens in sorted(files[model]):
            for group in CORE:
                target = values[model, tokens][group]
                curve = np.stack([values[reference, t][group] for t in budgets])
                state, lo, hi, est, linear = crossings(budgets, curve, target)
                resolved = float(np.isfinite(est[1:]).mean())
                out = dict(model=model, reference=reference, model_tokens=tokens, stratum=group,
                    target_nll=float(target[0]), status=state, reference_tokens_lower=lo,
                    reference_tokens_upper=hi, bootstrap_bracketed_fraction=resolved)
                if np.isfinite(est[0]):
                    out.update(reference_tokens_est=float(est[0]), efficiency_ratio=float(est[0]/tokens),
                               token_savings_fraction=float(1-tokens/est[0]),
                               linear_reference_tokens_est=float(linear[0]),
                               linear_token_savings_fraction=float(1-tokens/linear[0]))
                    if resolved >= .95:
                        for name, sample in (("reference_tokens", est), ("efficiency", est/tokens),
                                             ("token_savings", 1-tokens/est)):
                            out[name+"_ci_lo"], out[name+"_ci_hi"] = np.nanquantile(sample[1:], (.025, .975))
                rows.append(out)
    return rows


def format_budget(x, _=None):
    if x >= 1e9:
        return f"{x/1e9:g}B"
    return f"{x/1e6:g}M"


def plot(out, records, eval_rows, snapshot):
    plt.rcParams.update({"font.size":10, "pdf.fonttype":42, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.labelcolor":"#253450"})
    figure, (train, test) = plt.subplots(1, 2, figsize=(10.8, 4), layout="constrained")
    for model in COLORS:
        log = [r for r in records if r["model"]==model]
        if log:
            train.plot([r["tokens"] for r in log], [r["smoothed_nll"] for r in log],
                       label=model, color=COLORS[model], lw=1.9)
        ev = sorted((r for r in eval_rows if r["model"]==model and r["stratum"]=="overall"),
                    key=lambda r: r["tokens"])
        if ev:
            tokens = [r["tokens"] for r in ev]
            nll = np.array([r["point"] for r in ev])
            err = [nll-[r["ci_lo"] for r in ev], [r["ci_hi"] for r in ev]-nll]
            test.errorbar(tokens, nll, yerr=err, lw=1.6, marker="o", ms=4,
                          color=COLORS[model], capsize=2, label=model)
    test.set_xscale("log")
    test.set_xticks([62.652416e6, 131.072e6, 250e6, 500e6, 1e9, 2e9, 3e9],
                    labels=["63M", "131M", "250M", "500M", "1B", "2B", "3B"])
    train.xaxis.set_major_formatter(FuncFormatter(format_budget))
    train.axvline(snapshot, ls=":", lw=.8, color=COLORS[S], alpha=.55)
    for ax in (train, test):
        ax.set_xlabel("Effective training tokens")
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, fontsize=8)
    train.set_title("a  Training loss", loc="left", fontweight="bold")
    test.set_title("b  Frozen DCLM EVAL", loc="left", fontweight="bold")
    train.set_ylabel("Next-token NLL (nat), 13.1M-token trailing mean")
    test.set_ylabel("Next-token NLL (nat), 95% sequence CI")
    for ext in ("png", "pdf"):
        figure.savefig(out / f"current_loss_curves.{ext}", dpi=300, facecolor="white")
    plt.close(figure)


def main():
    p = ArgumentParser()
    p.add_argument("--out", type=Path, default=FOLLOWUP/"current_training_comparison")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    files = {A: eval_files(A0_REFERENCE) | eval_files(A0_500M), O: eval_files(ORACLE),
             S: eval_files(SHUFFLED),
             H: eval_files(HANDOFF/"cutover_eval") | eval_files(HANDOFF)}
    latest = train_log(SHUFFLED/"metrics.jsonl")
    last = max(latest)
    last_row = latest[last][1]
    # A running writer may land an EVAL after the initial log snapshot.
    files[S] = {t:path for t,path in files[S].items() if t <= last}
    ceiling = last + 262_144
    histories = {A: train_log(A0_TRAIN/"metrics.jsonl", ceiling),
                 O: train_log(ORACLE/"metrics.jsonl", ceiling), S: latest}
    if (HANDOFF/"metrics.jsonl").is_file():
        histories[H] = train_log(HANDOFF/"metrics.jsonl")
    records = []
    for model, history in histories.items():
        if not history:
            continue
        origin = 500_000_000 if model == H else 0
        common_end = min(max(history), last) if model != H else max(history)
        at = np.array([t for t in sorted(history) if origin+WINDOW <= t <= common_end])
        if len(at):
            for token, mean in zip(at, smooth_at(history, at, origin)):
                records.append(dict(model=model, tokens=int(token), smoothed_nll=float(mean),
                    training_nll=history[int(token)][0], trailing_tokens=WINDOW))
    measurements, supports = evaluate(files)
    eval_rows, diff_rows = make_eval_rows(files, measurements, supports)
    write_csv(out/"training_loss_curves.csv", records)
    keypoints = []
    for tokens in sorted({t for t in (62_652_416, 250_000_000, 500_000_000, last) if t <= last}):
        y = {m:float(smooth_at(histories[m], np.array([tokens]))[0])
             for m in (A, O, S) if max(histories[m]) >= tokens}
        keypoints.append(dict(tokens=tokens, **y,
            shuffled_minus_a0=y[S]-y[A] if A in y else None,
            shuffled_minus_oracle=y[S]-y[O] if O in y else None))
    write_csv(out/"training_loss_keypoints.csv", keypoints)
    write_csv(out/"eval_nll.csv", eval_rows)
    write_csv(out/"paired_frequency_gaps.csv", diff_rows)
    write_csv(out/"data_efficiency.csv", efficiency(files, measurements))
    plot(out, records, eval_rows, last)
    snapshot = {"observed_at":datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                "shuffled_tokens":last, "shuffled_step":last_row["step"],
                "shuffled_last_training_nll": last_row["loss"],
                "shuffled_tokens_per_second":last_row.get("tokens_per_second"),
                "eval_budgets":{m:sorted(x) for m,x in files.items()},
                "eval_sha256":TOK_SHA,"bootstrap_draws":1000,
                "efficiency":"reference tokens / model tokens, interpolation linear in log token budget"}
    (out/"snapshot.json").write_text(json.dumps(snapshot,indent=2)+"\n")
    print(json.dumps(snapshot,indent=2))


if __name__ == "__main__":
    main()
