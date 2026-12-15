"""Summarize frozen Attention replay and step probes with task-family bootstrap."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


PRIMARY = {"qwen06": (13,), "qwen35": (11, 15)}
MODEL_NAMES = {"qwen06": "Qwen3-0.6B", "qwen35": "Qwen3.5-2B"}
FUNCTION_WORDS = set("a an and as at be but by for from if in is it of or that the then to was were which with".split())
EDGE = ["doc_id", "family", "split", "source_id", "step_id", "query_kind"]
METADATA = ["distance", "key_count", "distance_error", "same_query"]
SOURCE = ["edge_mass", "edge_mass_full_span", "control_mass", "function_token_mean",
          "punct_token_mean", "first_token_mass", "write_norm", "ov_only_write_norm"]
METRICS = [*SOURCE, "edge_mean_per_token", "control_mean_per_token", "edge_minus_control_mass",
           "edge_minus_control_per_token", "edge_minus_function_per_token", "edge_minus_punct_per_token"]
BRANCH_PRIORITY = {"native": 0, "top10": 1, "rest10": 2}
PALETTE = {"native": "#343A40", "top10": "#B6582D", "rest10": "#12847F"}


def json_lines(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def seed_for(*entries):
    return int.from_bytes(hashlib.sha256(str(entries).encode()).digest()[:8], "little")


def family_estimates(data, iterations, seed):
    """Give each family one unit of weight with paired, shared bootstrap draws."""
    data = np.asarray(data, dtype=float)
    observed = np.isfinite(data)
    estimates = np.full((data.shape[1], 3), np.nan)
    masks = {}
    for column in range(data.shape[1]):
        masks.setdefault(observed[:, column].tobytes(), []).append(column)
    rng = np.random.default_rng(seed)
    for group in masks.values():
        valid = observed[:, group[0]]
        rows = data[valid][:, group]
        if not len(rows):
            continue
        estimates[group, 0] = rows.mean(axis=0)
        if len(rows) >= 3:
            weight = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=iterations)
            estimates[group, 1:] = np.quantile(weight @ rows / len(rows), [0.025, 0.975], axis=0).T
    return estimates, observed.sum(axis=0)


def summarize_attention(frame, tag, iterations):
    metadata = frame.drop_duplicates(EDGE).set_index(EDGE)[METADATA]
    frame = frame.copy()
    frame["edge_mean_per_token"] = frame.edge_mass / frame.key_count
    frame["control_mean_per_token"] = frame.control_mass / frame.key_count
    frame["edge_minus_control_mass"] = frame.edge_mass - frame.control_mass
    frame["edge_minus_control_per_token"] = frame.edge_mean_per_token - frame.control_mean_per_token
    frame["edge_minus_function_per_token"] = frame.edge_mean_per_token - frame.function_token_mean
    frame["edge_minus_punct_per_token"] = frame.edge_mean_per_token - frame.punct_token_mean
    frame = frame.groupby([*EDGE, "branch"], sort=False)[METRICS].mean().unstack("branch")
    metadata = metadata.reindex(frame.index)
    for cut in (5, 10, 20):
        top, rest = f"top{cut}", f"rest{cut}"
        frame = pd.concat([frame, pd.DataFrame({(metric, f"rest{cut}_minus_top{cut}"):
                                                frame[metric, rest] - frame[metric, top]
                                                for metric in METRICS})], axis=1)
    families = frame.index.get_level_values("family")
    by_family = frame.groupby(families, sort=True).mean()
    estimates, family_count = family_estimates(by_family.values, iterations, seed_for(*tag.values()))
    included = frame.notna()
    edge_count = included.sum(axis=0).to_numpy()
    document_count = included.groupby(level="doc_id").any().sum(axis=0).to_numpy()
    distances = metadata.distance.to_numpy()
    farthest = np.where(included.to_numpy(), distances[:, None], -1).max(axis=0)
    rows = []
    for i, ((metric, branch), (mean, low, high)) in enumerate(zip(frame.columns, estimates)):
        if not edge_count[i]:
            continue
        rows.append({**tag, "branch": branch, "metric": metric, "estimate": mean,
                     "ci_low": low, "ci_high": high, "families": int(family_count[i]),
                     "documents": int(document_count[i]), "edges": int(edge_count[i]),
                     "measured_max_distance": farthest[i]})
    return rows


def eligible_matches(meta):
    exact = meta.distance_error.eq(0)
    caliper = meta.distance_error.notna()
    far = meta.distance.ge(32)
    return {"exact": exact, "caliper": caliper, "same_query": caliper & meta.same_query.eq(1),
            "exact_far32": exact & far, "caliper_far32": caliper & far,
            "unmatched_included": pd.Series(True, index=meta.index)}


def native_probes(behavior, dataset):
    if behavior.empty or dataset == "proofwriter":
        return behavior
    kind = behavior.get("kind", pd.Series("", index=behavior.index))
    return behavior[kind.eq("verified_arithmetic_continuation")]


def attention_tables(attention, behavior, dataset, model, iterations):
    # Average heads, then layers inside the prescribed middle-layer scope.
    layers = sorted(attention.layer.unique())
    reduced = attention.groupby([*EDGE, "layer", "branch", *METADATA], dropna=False, sort=False)[SOURCE].mean().reset_index()
    primary = reduced[reduced.layer.isin(PRIMARY[model])]
    verified = native_probes(behavior, dataset)
    query_kind = "step_onset" if dataset == "proofwriter" else "verified_prefix"
    probes = {(row.doc_id, row.step_id, query_kind): bool(row.correct)
              for row in verified.drop_duplicates(["doc_id", "step_id"]).itertuples()}
    result, coverage = [], []
    scopes = [(f"L{layer}", reduced[reduced.layer.eq(layer)]) for layer in layers]
    if len(primary):
        scopes.insert(0, ("primary", primary))
    for scope, frame in scopes:
        holdout = frame[frame.split.eq("holdout")]
        items = holdout.drop_duplicates(EDGE).set_index(EDGE)
        if items.empty:
            continue
        judgment = pd.Series([probes.get((doc_id, step_id, kind)) for doc_id, _, _, _, step_id, kind in items.index],
                             index=items.index, dtype="object")
        for population, mask in (("all", pd.Series(True, index=items.index)),
                                 ("failed", judgment.eq(False)), ("correct", judgment.eq(True))):
            eligible = items.loc[mask]
            for match, selection in eligible_matches(eligible).items():
                studied = eligible.loc[selection]
                denominator = eligible.loc[eligible.distance.ge(32)] if match.endswith("far32") else eligible
                tag = {"dataset": dataset, "model": model, "scope": scope, "population": population,
                       "match": match, "split": "holdout"}
                coverage.append({**tag, "all_population_edges": len(eligible), "eligible_edges": len(denominator),
                                 "measured_edges": len(studied),
                                 "eligible_families": denominator.index.get_level_values("family").nunique(),
                                 "measured_families": studied.index.get_level_values("family").nunique(),
                                 "share": len(studied) / len(denominator) if len(denominator) else np.nan,
                                 "median_distance_error": studied.distance_error.median() if len(studied) else np.nan})
                if len(studied):
                    keep = pd.MultiIndex.from_frame(holdout[EDGE]).isin(studied.index)
                    result.extend(summarize_attention(holdout.loc[keep], tag, iterations))
    return result, coverage


def summarize_behavior(behavior, steps, iterations):
    if behavior.empty:
        return []
    b = behavior.copy()
    b["sum_correct"] = b.sum_choice.eq(b.gold)
    b["choice_disagreement"] = b.choice.ne(b.sum_choice)
    b["gold_mean_nll"] = [scores[gold] for scores, gold in zip(b.nll_mean, b.gold)]
    b["gold_sum_nll"] = [scores[gold] for scores, gold in zip(b.nll_sum, b.gold)]
    b["gold_margin"] = [min(v for i, v in enumerate(scores) if i != gold) - scores[gold]
                        for scores, gold in zip(b.nll_mean, b.gold)]
    scores = ["correct", "sum_correct", "choice_disagreement", "gold_mean_nll", "gold_sum_nll", "gold_margin"]
    rows = []
    b = b.merge(steps[["doc_id", "step_id", "teacher_forced_nll"]], on=["doc_id", "step_id"], how="left",
                validate="many_to_one")
    b["depth"] = b.doc_id.str.extract(r"-D(\d+)-", expand=False).fillna("")
    b["probe_kind"] = b.get("kind", pd.Series("derived_sentence_choice", index=b.index)).fillna("derived_sentence_choice")
    b["equal_candidate_tokens"] = [len(set(lengths)) == 1 for lengths in b.token_counts]
    scores.append("teacher_forced_nll")
    group_keys = ["dataset", "model", "split"]
    for ids, split in b.groupby(group_keys, sort=True):
        subsets = [("all", "all", split)]
        equal_length = split[split.equal_candidate_tokens]
        if not equal_length.empty:
            subsets.append(("all", "equal_candidate_tokens", equal_length))
        if ids[0] != "proofwriter":
            subsets += [("all", kind, part) for kind, part in split.groupby("probe_kind")]
        if ids[0] == "proofwriter":
            subsets += [(str(depth), "all", part) for depth, part in split.groupby("depth") if depth]
            root = split[split.step_id.eq(split.groupby("doc_id").step_id.transform("max"))]
            subsets.append(("all", "proof_root_conclusion", root))
            subsets += [(str(depth), "proof_root_conclusion", part) for depth, part in root.groupby("depth") if depth]
        for depth, probe_kind, group in subsets:
            tag = {**dict(zip(group_keys, ids)), "depth": depth, "probe_kind": probe_kind, "probes": len(group),
                   "documents": group.doc_id.nunique(), "families": group.family.nunique()}
            by_family = group.groupby("family")[scores].mean()
            stats, counts = family_estimates(by_family.values, iterations, seed_for(*tag.values()))
            for i, (metric, (mean, low, high)) in enumerate(zip(scores, stats)):
                rows.append({**tag, "metric": metric, "family_mean": mean, "ci_low": low, "ci_high": high,
                             "metric_families": int(counts[i]), "probe_mean": group[metric].mean(),
                             "count": int(group[metric].sum()) if metric in scores[:3] else np.nan})
    return rows


def layer_audits(path, dataset, model):
    rows = []
    for record in json_lines(path / "attention_numeric_audit.jsonl"):
        for cut, values in record["cuts"].items():
            rows.append({"dataset": dataset, "model": model, "layer": record["layer"], "cut": int(cut),
                         "native_output_relative_rmse": record.get("native_output_relative_rmse", np.nan), **values})
    result = []
    if rows:
        for (layer, cut), group in pd.DataFrame(rows).groupby(["layer", "cut"]):
            result.append({"dataset": dataset, "model": model, "layer": layer, "cut": cut,
                           "documents": len(group), "additivity_max_abs": group.additivity_max_abs.max(),
                           "native_fp32_max_abs": group.native_fp32_max_abs.max(),
                           "native_output_relative_rmse_max": group.native_output_relative_rmse.max(),
                           "mixed_rms_median": group.mixed_rms.median()})
    return result


def case_selection(run, attention, behavior, steps, dataset, model):
    """Take one success and one failure per run, selected without spectral outcomes."""
    if behavior.empty:
        return []
    native = attention[attention.branch.eq("native") & attention.split.eq("holdout") &
                       attention.layer.isin(PRIMARY[model])]
    if dataset != "proofwriter":
        native = native[native.query_kind.eq("verified_prefix")]
    step_index = {(row.doc_id, row.step_id): row for row in steps.itertuples()}
    roles = [True, False]
    available = {}
    verified = native_probes(behavior, dataset)
    for probe in verified[verified.split.eq("holdout")].to_dict("records"):
        available.setdefault((probe["doc_id"], probe["step_id"]), probe)
    eligible = native[native.distance.ge(32) & native.control_mass.notna()]
    cases = []
    wanted = {}
    for correctness in roles:
        judgments = {key for key, probe in available.items() if probe["correct"] == correctness}
        choose = pd.MultiIndex.from_frame(eligible[["doc_id", "step_id"]]).isin(judgments)
        rank = eligible.loc[choose].sort_values(["distance_error", "distance", "doc_id", "step_id", "edge_mass"],
                                               ascending=[True, False, True, True, False], kind="stable")
        if rank.empty:
            # A readable selection falls back to shorter edges and verifies that its match exists.
            choose = pd.MultiIndex.from_frame(native[["doc_id", "step_id"]]).isin(judgments)
            rank = native.loc[choose & native.control_mass.notna()].sort_values(
                ["distance_error", "distance", "doc_id", "step_id", "edge_mass"],
                ascending=[True, False, True, True, False], kind="stable")
        if rank.empty:
            continue
        row = rank.iloc[0]
        doc, step, source, layer, head = (row[key] for key in ("doc_id", "step_id", "source_id", "layer", "head"))
        edge_fields = (attention.doc_id.eq(doc) & attention.step_id.eq(step) & attention.source_id.eq(source) &
                       attention.layer.eq(layer) & attention['head'].eq(head))
        selected = attention[edge_fields & attention.branch.isin(BRANCH_PRIORITY)].set_index("branch")
        comparison = step_index.get((doc, int(row.nonedge_source_id)))
        item = {"doc_id": doc, "step_id": int(step), "source_id": int(source), "layer": int(layer),
                "head": int(head), "model": model, "correct": bool(correctness), "distance": int(row.distance),
                "distance_error": int(row.distance_error), "matched_step": comparison.text if comparison else None,
                "options": available[doc, step]["options"], "gold": available[doc, step]["gold"],
                "choice": available[doc, step]["choice"], "sum_choice": available[doc, step]["sum_choice"],
                "nll_mean": available[doc, step]["nll_mean"], "nll_sum": available[doc, step]["nll_sum"],
                "teacher_forced_nll": step_index[(doc, step)].teacher_forced_nll,
                "dataset": dataset, "query_kind": row.query_kind,
                "verification": available[doc, step].get("verification"), "parts": {}}
        for branch, values in selected.iterrows():
            item["parts"][branch] = {"edge_mass": float(values.edge_mass), "control_mass": float(values.control_mass),
                                      "ov_only_write_norm": float(values.ov_only_write_norm) if pd.notna(values.ov_only_write_norm) else None,
                                      "function_token_mean": float(values.function_token_mean) if pd.notna(values.function_token_mean) else None}
        wanted[doc, step, source, layer] = item
        cases.append(item)
    case_path = run / "attention_cases.jsonl"
    if not case_path.is_file():
        return cases
    for record in json_lines(case_path):
        key = tuple(record[k] for k in ("doc_id", "step_id", "source_id", "layer"))
        selected = wanted.get(key)
        if selected is None or record["branch"] not in selected["parts"]:
            continue
        head = selected["head"]
        selected.update({k: record[k] for k in ("query_index", "query_token", "source_true", "step_text", "source_key_start", "source_key_end")})
        tokens = record["heads"][head]
        for token in tokens:
            token["is_edge"] = record["source_key_start"] <= token["index"] < record["source_key_end"]
            token["is_function_word"] = (record["query_index"] - 31 <= token["index"] <= record["query_index"]
                                         and not token["is_edge"] and token["token"].strip().lower() in FUNCTION_WORDS)
        selected["parts"][record["branch"]]["tokens"] = tokens
    return cases


def separate_cases(behavior, steps, native_cases):
    """Supply an independently scored example when a trace-linked case has no match."""
    if behavior.empty or "kind" not in behavior.columns:
        return []
    eligible = behavior[behavior.kind.str.startswith("separate_") & behavior.split.eq("holdout")]
    cases = []
    keys = ["doc_id", "step_id", "model", "dataset", "correct", "options", "gold", "choice", "sum_choice",
            "nll_mean", "nll_sum", "kind", "verification"]
    for correct in {True, False} - {case["correct"] for case in native_cases}:
        choice = eligible[eligible.correct.eq(correct)].sort_values(["doc_id", "step_id"])
        if choice.empty:
            continue
        result = {key: choice.iloc[0].get(key) for key in keys}
        span = steps[steps.doc_id.eq(result["doc_id"]) & steps.step_id.eq(result["step_id"])]
        result.update(correct=bool(correct), step_id=int(result["step_id"]), gold=int(result["gold"]),
                      choice=int(result["choice"]), sum_choice=int(result["sum_choice"]),
                      step_text=span.iloc[0].text if len(span) else "", query_kind="separate_prompt", parts={})
        cases.append(result)
    return cases


def plot_attention(rows, out):
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.65), sharey=True)
    main = []
    figure_match = "exact_far32"
    if not data.empty:
        population = ((data.dataset.eq("proofwriter") & data.population.eq("all")) |
                      (data.dataset.eq("openthoughts") & data.population.eq("failed")))
        audited = data[population & data.scope.eq("primary") & data.branch.eq("native") &
                       data.metric.eq("edge_minus_control_per_token") & data.families.ge(3)]
        if audited.match.eq("exact").sum() > audited.match.eq(figure_match).sum():
            figure_match = "exact"
    for dataset in ("proofwriter", "openthoughts"):
        for model in MODEL_NAMES:
            if data.empty:
                continue
            group = data[(data.dataset.str.lower().str.replace("-", "").str.startswith(dataset)) &
                         data.model.eq(model) & data.scope.eq("primary") & data.match.eq(figure_match) &
                         data.population.eq("all" if dataset == "proofwriter" else "failed")]
            if (data.dataset.eq(dataset) & data.model.eq(model)).any():
                label = "ProofWriter" if dataset == "proofwriter" else "OpenThoughts failures"
                support = group[group.branch.isin(BRANCH_PRIORITY) &
                                group.metric.eq("edge_minus_control_per_token")].families
                count = f" · n={min(support)}" if len(support) else ""
                failed_observed = (data.dataset.eq(dataset) & data.model.eq(model) & data.population.eq("failed")).any()
                no_data = "No verified step failures" if dataset == "openthoughts" and not failed_observed else "No eligible exact match"
                main.append((f"{label}\n{MODEL_NAMES[model]}{count}", group, no_data))
    definitions = (("A  Dependency specificity", "edge_minus_control_per_token", "Premise − matched non-edge"),
                   ("B  Premise vs. local syntax", "edge_minus_function_per_token", "Premise − local function word"))
    for panel, (title, metric, label) in zip(axes, definitions):
        panel.axvline(0, color="#8B959D", linestyle="--", linewidth=0.9, zorder=0)
        for position, (_, group, no_data) in enumerate(main):
            for branch, order in BRANCH_PRIORITY.items():
                data_row = group[group.metric.eq(metric) & group.branch.eq(branch)]
                if data_row.empty:
                    continue
                row = data_row.iloc[0]
                y = position + (order - 1) * 0.20
                point = 100 * row.estimate
                if np.isfinite(row.ci_low) and np.isfinite(row.ci_high):
                    panel.hlines(y, 100 * row.ci_low, 100 * row.ci_high, color=PALETTE[branch], linewidth=1.40)
                panel.plot(point, y, "o", color=PALETTE[branch], markeredgecolor="white", markeredgewidth=0.5,
                           markersize=5.7, zorder=2)
            if not group.metric.eq(metric).any():
                panel.text(0.63, position, no_data, va="center", ha="center", fontsize=8,
                           color="#6D757B", transform=panel.get_yaxis_transform())
        if not main:
            panel.text(0.5, 0.5, "No exact matched holdout edges", transform=panel.transAxes, ha="center", va="center")
        panel.set_title(title, loc="left", fontweight="bold", fontsize=11)
        panel.set_xlabel(f"{label}\nAttention mass per key token (pp)", fontsize=9)
        panel.grid(axis="x", linewidth=0.6, alpha=0.22)
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.tick_params(axis="y", which="both", length=0, labelsize=8.5)
        panel.tick_params(axis="x", labelsize=8)
    axes[0].set_yticks(range(len(main)), [label for label, _, _ in main])
    if main:
        axes[0].set_ylim(len(main) - 0.50, -0.50)
    handles = [Line2D([0], [0], color=PALETTE[branch], marker="o", markersize=5, linewidth=1.4,
                      label=label) for branch, label in zip(BRANCH_PRIORITY, ("Native", "Top 10%", "Remaining"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91), frameon=False, ncols=3, fontsize=9)
    fig.suptitle("Mid-layer attention on reasoning dependencies", y=0.99, fontsize=14, fontweight="bold")
    match_note = "exact distances ≥32 tokens" if figure_match == "exact_far32" else "exact distances, all ranges"
    fig.text(0.5, 0.034, f"Held-out families · {match_note} · 95% family bootstrap intervals",
             ha="center", color="#45505A", fontsize=8)
    fig.subplots_adjust(left=0.22, right=0.976, top=0.77, bottom=0.22, wspace=0.22)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"fig3_midlayer_attn_svd_edges.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return figure_match


def write_cases(cases, output):
    def snippet(value):
        if not value:
            return "—"
        single_line = " ".join(value.split()).replace("`", "′")
        return single_line if len(single_line) <= 420 else single_line[:417] + "…"

    lines = ["# Round 1 Attention 与逐步结论个案", "",
             "每个模型与面板各选一条成功和一条失败，视覆盖而定。优先取至少 32 token 的边，再按匹配误差、距离、题目 ID 和原生注意力质量排序。切片沿用同一层和 head。`*` 标出前提跨度内的 token，`†` 标出距离 31 token 内命中词表的功能词。缺少匹配边的 OpenThoughts 可用单独提示的行为样例补充。", ""]
    for case in cases:
        summary = "成功" if case["correct"] else "失败"
        if case["query_kind"] == "separate_prompt":
            lines.extend([f"## {case['dataset']} · {MODEL_NAMES[case['model']]} · 独立提示{summary}", "",
                          f"样本 `{case['doc_id']}`，关联步骤 {case['step_id']}，校验类型 `{case['kind']}`。",
                          f"金标 `{case['options'][case['gold']]}`，平均 NLL 预测 `{case['options'][case['choice']]}`。",
                          f"原轨迹步骤 `{snippet(case.get('step_text'))}`。",
                          f"候选平均 NLL `{case['nll_mean']}` nat/token。", ""])
            continue
        lines.extend([f"## {case['dataset']} · {MODEL_NAMES[case['model']]} · {summary}", "",
                      f"样本 `{case['doc_id']}`，步骤 {case['step_id']}，L{case['layer']} head {case['head']}。真实边距离 {case['distance']} token，匹配误差 {case['distance_error']} token。", "",
                      f"- 金标 `{case['options'][case['gold']]}`",
                      f"- 平均 NLL 预测 `{case['options'][case['choice']]}`。总 NLL 预测 `{case['options'][case['sum_choice']]}`。",
                      f"- 各候选平均 NLL `{case['nll_mean']}` nat/token，金标轨迹步骤 NLL `{case['teacher_forced_nll']:.4f}` nat/token。",
                      f"- 目标步骤 `{snippet(case.get('step_text'))}`，查询位置 {case.get('query_index', '—')}，token `{snippet(case.get('query_token'))}`。",
                      f"- 真前提 `{snippet(case.get('source_true'))}`", f"- 匹配非边 `{snippet(case.get('matched_step'))}`", "",
                      "| 读数 | 真边质量 | 非边质量 | 局部功能词每 token | 权重最大的 token |",
                      "|---|---:|---:|---:|---|"])
        for branch in BRANCH_PRIORITY:
            branch_values = case["parts"].get(branch)
            if branch_values is None:
                continue
            shown = [(item["token"].replace("\n", "\\n").replace("|", "\\|")[:40], item["mass"],
                      ("*" if item["is_edge"] else "") + ("†" if item["is_function_word"] else ""))
                     for item in branch_values.get("tokens", [])]
            tokens = ", ".join(f"`{token}`{marker} {100 * mass:.2f}%" for token, mass, marker in shown)
            function = branch_values["function_token_mean"]
            function_label = f"{100 * function:.2f}%" if function is not None else "—"
            lines.append(f"| {branch} | {100 * branch_values['edge_mass']:.2f}% | {100 * branch_values['control_mass']:.2f}% | {function_label} | {tokens} |")
        lines.append("")
    (output / "attention_cases_readable.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (output / "attention_cases_selected.jsonl").open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=4000)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    effects, coverage, behavior_rows, case_rows, audit_rows = [], [], [], [], []
    failures, step_tables, known = [], [], set()
    for run in args.input:
        attention = pd.read_csv(run / "attention_rows.csv.gz", low_memory=False)
        if "query_kind" not in attention:
            attention["query_kind"] = "step_onset"
        if "ov_only_write_norm" not in attention:
            attention["ov_only_write_norm"] = np.nan
        behavior = pd.DataFrame(json_lines(run / "behavior.jsonl"))
        steps = pd.DataFrame(step for doc in json_lines(run / "token_alignment.jsonl") for step in doc["steps"])
        ids = steps[["dataset", "model"]].drop_duplicates().to_records(index=False).tolist()
        if len(ids) != 1 or ids[0] in known:
            raise ValueError(f"Expected a single unique dataset/model per run, got {ids} from {run}")
        dataset, model = ids[0]
        known.add(ids[0])
        result, counts = attention_tables(attention, behavior, dataset, model, args.bootstrap)
        effects += result
        coverage += counts
        behavior_rows += summarize_behavior(behavior, steps, args.bootstrap)
        native_cases = case_selection(run, attention, behavior, steps, dataset, model)
        case_rows += native_cases
        case_rows += separate_cases(behavior, steps, native_cases)
        audit_rows += layer_audits(run, dataset, model)
        if not behavior.empty:
            failed = behavior.loc[~behavior.correct].merge(
                steps[["doc_id", "step_id", "text", "start", "end", "teacher_forced_nll"]],
                on=["doc_id", "step_id"], how="left", validate="many_to_one")
            failed["predicted_answer"] = [options[choice] for options, choice in zip(failed.options, failed.choice)]
            failed["gold_answer"] = [options[gold] for options, gold in zip(failed.options, failed.gold)]
            failed = failed.rename(columns={"text": "target_step_text", "start": "step_start_token", "end": "step_end_token"})
            for key in ("options", "nll_mean", "nll_sum", "token_counts"):
                failed[key] = failed[key].map(lambda value: json.dumps(value, ensure_ascii=False))
            failures.append(failed.drop(columns=["prompt"], errors="ignore"))
        step_tables.append(steps)
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {"attention_family_effects": effects, "attention_match_coverage": coverage,
              "behavior_family_summary": behavior_rows, "attention_numeric_summary": audit_rows}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)
    if failures:
        pd.concat(failures, ignore_index=True).to_csv(args.out / "behavior_failures.csv", index=False)
    pd.concat(step_tables, ignore_index=True).to_csv(args.out / "teacher_forced_steps.csv", index=False)
    write_cases(case_rows, args.out)
    figure_match = plot_attention(effects, args.out)
    notes = {
        "input_directories": [str(path.resolve()) for path in args.input],
        "bootstrap_draws": args.bootstrap,
        "aggregation": "Attention is averaged over heads, prescribed layers, then edges within each family and equally across families. Branch contrasts use paired edge subtraction and shared family resamples. Intervals are omitted with fewer than three families.",
        "primary_scope": PRIMARY,
        "primary_match": "exact_far32",
        "figure_match": figure_match,
        "figure_match_rule": "Show exact far controls unless including all exact distances adds a model-panel group with at least three independent families.",
        "match_policy": "Exact uses zero token-distance error. Caliper uses the recorded match. Same query is the subset of caliper rows whose selected control shares the query. Far subsets require distance at least 32 tokens.",
        "case_population": "ProofWriter compares derived-sentence options at step onset. OpenThoughts trace-linked success/failure uses verified-arithmetic-prefix queries only. Separate reference and code prompts appear only in behavior tables.",
        "attention_units": "Probability mass, probability mass per token, or Euclidean output-write vector norm as named. OV-only fixes native Q/K probabilities and splits V. Fig. 3 uses percentage points per token. n denotes eligible families for panel A.",
    }
    (args.out / "attention_behavior_manifest.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(effects)} effect rows, {len(coverage)} coverage rows, {len(case_rows)} attention cases to {args.out}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
