"""Summarize paired intervention NLL, router fidelity and independent refit diagnostics."""
import argparse
import json
from pathlib import Path

import numpy as np

from core import CONFIGS, E, PARENT, SEQ
from metrics import adjusted_rand, aggregate, bootstrap, contingency, record, write_rows
from summarize import analyze_load, sample_denominators

COMMON = ("native", "global_mse", "global_nll", "prior_mse_sae")
PRIMARY = ("rare_target", "sae_low")
GATE = ("global_mse", "global_nll", "fixed", "random")
ROUTES = ("sae", "sae_uniform", "hidden", "hidden_uniform", "fixed", "random", "oracle",
          "priced_oracle", "warm_start_nll_oracle", "random_uniform", "random_hidden", "random_hidden_uniform",
          "sae_calibrated", "sae_calibrated_uniform", "random_calibrated", "random_calibrated_uniform")
MATCH = {"sae_uniform": "random_uniform", "hidden": "random_hidden", "hidden_uniform": "random_hidden_uniform",
         "sae_calibrated": "random_calibrated", "sae_calibrated_uniform": "random_calibrated_uniform"}
PREDICTIVE = ("sae", "sae_uniform", "hidden", "hidden_uniform", "sae_calibrated", "sae_calibrated_uniform")


def load(path):
    with np.load(path) as data:
        return dict(data)


def paired(out, v, arms, shared):
    inv, draws = bootstrap(v["positions"] // SEQ)
    rows, decisions = [], {}
    for cohort, weight in sample_denominators(out, v).items():
        denom = aggregate(weight, inv, draws)
        n, units = np.count_nonzero(weight), draws.shape[1]

        def summarize(model, metric, score, ref=""):
            record(rows, score, panel="Frozen EVAL", cohort=cohort, model=model, metric=metric,
                   reference=ref, n=int(n), units=units)

        def mean(thing):
            return aggregate(np.asarray(thing, dtype=np.float64) * weight, inv, draws) / denom

        common = {arm: mean(shared[arm]) for arm in COMMON}
        for arm, scores in common.items():
            summarize(arm, "NLL", scores)
            if arm != "native":
                summarize(arm, "NLL_delta", scores - common["native"], "native")
        summarize("global_nll", "NLL_delta", common["global_nll"] - common["global_mse"], "global_mse")
        summarize("prior_mse_sae", "NLL_delta", common["prior_mse_sae"] - common["global_mse"], "global_mse")
        metrics = {}
        for name, arr in arms.items():
            k = int(name[1])
            a = {**common, **{arm: mean(arr[arm]) for arm in ROUTES if arm in arr}}
            metrics[name] = a
            for arm in ROUTES:
                random_control = MATCH.get(arm, "random")
                gate = (*GATE[:3], random_control)
                if arm not in arr:
                    continue
                value = a[arm]
                summarize(f"{name}/{arm}", "NLL", value)
                for baseline in ("native", *gate, "prior_mse_sae"):
                    if baseline != arm:
                        summarize(f"{name}/{arm}", "NLL_delta", value - a[baseline], baseline)
                if arm in PREDICTIVE:
                    for baseline in ("fixed", random_control, "global_nll"):
                        oracle_gain = a[baseline] - a["oracle"]
                        if np.all(oracle_gain > 0):
                            retention = (a[baseline] - value) / oracle_gain
                            summarize(f"{name}/{arm}", "oracle_NLL_gain_retained", retention, baseline)
                if cohort in PRIMARY and arm in ("oracle", "priced_oracle", *PREDICTIVE):
                    differences = {
                        base: [float(x) for x in (value[0] - a[base][0],
                                                 *np.quantile(value[1:] - a[base][1:], [.025, .975]))]
                        for base in gate
                    }
                    decisions.setdefault(f"{name}/{arm}", {})[cohort] = differences
            summarize(name, "target_entropy", mean(arr["target_entropy"]))
            summarize(name, "uniform_target_kl", mean(arr["uniform_target_kl"]))
            for method in ("sae", "hidden"):
                for diagnostic in ("kl", "target_mass", "hard_overlap"):
                    summarize(f"{name}/{method}", diagnostic, mean(arr[f"{method}_{diagnostic}"]))
            summarize(f"{name}/sae", "NLL_delta", a["sae"] - a["hidden"], "hidden")
            summarize(f"{name}/sae_calibrated", "NLL_delta", a["sae_calibrated"] - a["sae"], "sae")
            if k == 2:
                summarize(f"{name}/sae", "NLL_delta", a["sae"] - a["sae_uniform"], "sae_uniform")
                summarize(f"{name}/sae_calibrated", "NLL_delta",
                          a["sae_calibrated"] - a["sae_calibrated_uniform"], "sae_calibrated_uniform")
        for suffix in ("", "_route_selected"):
            one, two = metrics[f"k1_r128{suffix}"], metrics[f"k2_r64{suffix}"]
            for arm in ("sae", "oracle", "priced_oracle", "fixed", "random", "hidden", "sae_calibrated"):
                summarize(f"k2_r64{suffix}/{arm}", "NLL_delta", two[arm] - one[arm], f"k1_r128{suffix}/{arm}")
            summarize(f"k2_r64{suffix}/sae_uniform", "NLL_delta", two["sae_uniform"] - one["sae"],
                      f"k1_r128{suffix}/sae")
            summarize(f"k2_r64{suffix}/sae_calibrated_uniform", "NLL_delta",
                      two["sae_calibrated_uniform"] - one["sae_calibrated"], f"k1_r128{suffix}/sae_calibrated")
    for key, result in decisions.items():
        result["beats_both_global_on_both_cohorts"] = all(
            result[c][b][2] < 0 for c in PRIMARY for b in GATE[:2])
        matched = MATCH.get(key.split("/")[-1], "random")
        result["passes_all"] = all(result[c][b][2] < 0 for c in PRIMARY for b in (*GATE[:3], matched))
    return rows, decisions


def diagnostics(out, d, v, arms):
    inv, w = bootstrap(v["positions"] // SEQ)
    total = aggregate(v["sample_weight"], inv, w)
    ranks_rows, experts = [], []
    norm_cut = float(np.quantile(np.linalg.norm(d["teacher"], axis=1), .95))
    norm = np.linalg.norm(v["teacher"], axis=1)
    mask = np.ones(len(norm), dtype=bool)
    for k, rank in CONFIGS:
        key = f"k{k}_r{rank}"
        previous = load(PARENT / f"{key}_raw_eval.npz")
        current = load(out / f"{key}_stability.npz")
        measurements = {}
        for method, series in (("MSE", previous), ("NLL", current)):
            overlap = series["refit_overlap"]
            jaccard = aggregate((overlap / (2 * k - overlap)) * v["sample_weight"], inv, w) / total
            ari = adjusted_rand(contingency(series["refit_dom_a"], series["refit_dom_b"], inv, w, E, E))
            measurements[method] = dict(ARI=ari, Jaccard=jaccard)
            for metric, score in measurements[method].items():
                record(ranks_rows, score, panel="Independent DEV refits", cohort="overall",
                       model=f"{key}/{method}", metric=metric, n=len(overlap), units=w.shape[1])
        for metric, value in measurements["NLL"].items():
            record(ranks_rows, value - measurements["MSE"][metric], panel="Independent DEV refits", cohort="overall",
                   model=f"{key}/NLL", metric=metric + "_delta", reference="MSE", n=len(norm), units=w.shape[1])
        for method, ids in (("MSE_oracle", previous["oracle_ids"]), ("MSE_SAE", previous["sae_ids"]),
                            ("NLL_oracle", arms[key]["oracle_ids"]), ("NLL_priced_oracle", arms[key]["priced_oracle_ids"]),
                            ("NLL_SAE", arms[key]["sae_ids"]), ("NLL_hidden", arms[key]["hidden_ids"]),
                            ("NLL_random", arms[key]["random_ids"]),
                            ("NLL_SAE_DEV_selected", arms[key + "_route_selected"]["sae_ids"]),
                            ("NLL_SAE_calibrated", arms[key]["sae_calibrated_ids"]),
                            ("NLL_SAE_DEV_selected_calibrated", arms[key + "_route_selected"]["sae_calibrated_ids"])):
            analyze_load(experts, key, method, ids, v, norm, norm_cut, mask, "overall")
    prior4 = load(PARENT / "k4_r32_raw_eval.npz")
    score = adjusted_rand(contingency(prior4["refit_dom_a"], prior4["refit_dom_b"], inv, w, E, E))
    record(ranks_rows, score, panel="Independent DEV refits", cohort="overall", model="k4_r32/MSE", metric="ARI",
           n=len(norm), units=w.shape[1])
    return ranks_rows, experts


def run(out):
    d, v = (load(PARENT / f"{split}_panel.npz") for split in ("DEV", "EVAL"))
    common = load(out / "common_eval.npz")
    arms = {f"k{k}_r{r}{suffix}": load(out / f"k{k}_r{r}{suffix}_arms.npz")
            for k, r in CONFIGS for suffix in ("", "_route_selected")}
    measures, decision = paired(out, v, arms, common)
    stability, experts = diagnostics(out, d, v, arms)
    write_rows(out / "summary.csv", measures + stability + experts)
    write_rows(out / "stability.csv", stability)
    write_rows(out / "expert_diagnostics.csv", experts)
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(f"{len(measures)} performance, {len(stability)} stability, {len(experts)} expert rows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
