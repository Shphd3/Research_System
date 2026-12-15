"""Render the Narrow896 readout intervention and E16 HIFER audit."""
import argparse
import base64
import csv
from datetime import datetime, timedelta, timezone
from html import escape
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_narrow896_losses import BLUE, GRAY, PURPLE, axes_style


ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = Path("/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/analysis_readout_hifer")
OUT = ROOT / "daily_research_reports/1129/meeting_report"
LEVELS = [0, 1, 2, 3, 4, -1]
LEVEL_LABELS = ["L5\nd=0", "L4\nd=1", "L3\nd=2", "L2\nd=3", "L1\nd=4", "Isolated"]
COLORS = [GRAY, BLUE, PURPLE, "#b16c27"]
INK = "#233245"
MUTED = "#526578"


def read(path):
    return json.loads(path.read_text())


def save(fig, stem):
    for suffix in (".png", ".pdf"):
        path = stem.with_suffix(suffix)
        tmp = stem.with_suffix(suffix + ".tmp")
        fig.savefig(tmp, dpi=200, format=suffix[1:], facecolor=fig.get_facecolor())
        tmp.replace(path)
    plt.close(fig)


def interval(ax, x, values, color, label=None, marker="o", **kwargs):
    y = np.array([row[0] for row in values])
    lo, hi = np.array([row[1:] for row in values]).T
    ax.vlines(x, lo, hi, color=color, linewidth=1.45, alpha=.85)
    ax.plot(x, y, marker=marker, linestyle="None", color=color, label=label, **kwargs)


def hifer_figure(audit, domains, out):
    fig, (counts, nll, purity) = plt.subplots(1, 3, figsize=(14.6, 5.4))
    fig.subplots_adjust(left=.061, right=.986, top=.775, bottom=.215, wspace=.42)
    x = np.arange(len(LEVELS))
    data = {item["depth"]: item for item in audit["EVAL"]["coverage"]["levels"]}
    bottom = np.zeros(len(x))
    colors = ["#dadee3", "#92bfc3", "#276f82"]
    for const, name, color in zip(("p0", "p1", "p2_or_more"), ("0", "1", "≥2"), colors):
        value = np.array([data[d][const] for d in LEVELS]) * 100
        counts.bar(x, value, bottom=bottom, label=name, color=color, width=.73)
        bottom += value
    counts.set(ylabel="Prediction positions (%)", ylim=(0, 109), title="A  Positive events per position")
    counts.legend(loc="lower left", ncols=3, frameon=True, title="Events at the depth", fontsize=8, title_fontsize=8)
    for i, depth in enumerate(LEVELS):
        counts.text(i, 102, f"{data[depth]['mean_count']:.2f}", ha="center", va="bottom", fontsize=8, color=MUTED)

    nll.axhline(0, color=GRAY, ls="--", lw=.8)
    for i, tokens in enumerate(sorted({item["effective_tokens"] for item in audit["native_nll"]})):
        measurements = {item["depth"]: item for item in audit["native_nll"] if item["effective_tokens"] == tokens}
        report = [tuple(measurements[d][field] for field in ("delta_nll", "ci_low", "ci_high")) for d in LEVELS]
        interval(nll, x + .20 * (i - 1), report, COLORS[i], f"{tokens / 1e9:g}B", markersize=4.7)
    nll.set(ylabel="Candidate − A0 (nats/token)", title="B  Native NLL by activation depth")
    nll.legend(loc="upper right", ncols=3, frameon=False, fontsize=8)

    if domains:
        purity.axhline(12.5, color=GRAY, ls="--", lw=.85, alpha=.8, label="Chance")
        domain = {item["depth"]: item for item in domains["levels"]}
        real = [(100 * domain[d]["test_purity"], *(100 * np.array(domain[d]["test_ci"]))) for d in LEVELS]
        null = [(100 * domain[d]["matched_shuffled_depth"],
                 *(100 * np.array(domain[d]["matched_shuffled_depth_ci"]))) for d in LEVELS]
        interval(purity, x - .10, real, BLUE, "Original graph", markersize=4.8)
        interval(purity, x + .10, null, GRAY, "Support-matched depth shuffle", marker="D", markersize=4.1, alpha=.8)
        for i, depth in enumerate(LEVELS):
            purity.text(i, 40.7, f"{domain[depth]['eligible_fit_nodes']:,}", ha="center", va="bottom", fontsize=8, color=MUTED)
        purity.set(ylabel="Held-out topic purity (%)", title="C  arXiv labels by activation depth", ylim=(10, 43.2))
        purity.legend(loc="lower left", frameon=True, fontsize=8)
    for ax in (counts, nll, purity):
        ax.set(xticks=x, xticklabels=LEVEL_LABELS, xlim=(-.55, len(x) - .45))
    axes_style((counts, nll, purity))
    fig.text(.061, .935, "HIFER coactivation and held-out prediction", fontsize=20, weight="bold", color=INK)
    fig.text(.061, .877, "Frozen Qwen3-0.6B / E16 graph   •   30,000 feature IDs   •   L5 base constituent → L1 deepest composite",
             fontsize=11, color=MUTED)
    fig.text(.061, .103, "A  2,097,152 EVAL positions; labels above bars are means.   B  Positive activation-event weights; 95% paired sequence intervals.",
             fontsize=9, color=MUTED)
    fig.text(.061, .058, "C  8 arXiv labels with 64 test records each; document-bootstrap intervals; matched null range from depth permutations. Top labels give feature counts.",
             fontsize=9, color=MUTED)
    save(fig, out / "narrow896_hifer_layers")


def nll_tuple(values):
    return tuple(values[key] for key in ("nll", "ci_low", "ci_high"))


def refit_table(readouts, confirmed, output):
    rows = []
    panels = [(f"{item['tokens'] / 1e9:g}B first 128", item["tokens"], item["bands"], item["arms"]) for item in readouts]
    panels += [(f"{item['tokens'] / 1e9:g}B confirmation", item["tokens"], item["confirmation"]["bands"], item["arms"])
               for item in confirmed]
    for scope, tokens, mapping, arms in panels:
        for band, data in mapping.items():
            for mode in ("native", "temperature", "refit"):
                for name in ("A0", "Narrow896", "gap"):
                    rows.append((scope, tokens, band, mode, name, data["weights"], data["sequences"], *nll_tuple(data[mode][name])))
            for compare in ("A0_refit_minus_native", "Narrow896_refit_minus_native", "temperature_recovery",
                            "refit_recovery", "allow_zero_gap", "allow_zero_recovery"):
                if compare in data:
                    values = data[compare]
                elif compare == "allow_zero_gap":
                    best = [min(arm["candidate_steps"], key=lambda x: x["dev_nll"])["step"] for arm in arms.values()]
                    if len(set(bool(step) for step in best)) > 1:
                        continue
                    values = data["refit" if best[0] else "temperature"]["gap"]
                elif compare == "allow_zero_recovery":
                    if len(set(bool(step) for step in best)) > 1:
                        continue
                    values = data["refit_recovery" if best[0] else "temperature_recovery"]
                else:
                    continue
                rows.append((scope, tokens, band, compare, "contrast", data["weights"], data["sequences"], *nll_tuple(values)))
    path = output / "narrow896_frozen_readout.csv"
    with path.open("w", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["panel", "tokens", "frequency_band", "measurement", "arm_or_contrast", "weight",
                         "sequences", "nll_or_delta", "ci_low", "ci_high"])
        writer.writerows(rows)


def readout_figure(readouts, confirmed, out):
    fig, (gap, recovery) = plt.subplots(1, 2, figsize=(14.8, 6))
    fig.subplots_adjust(left=.075, right=.982, top=.77, bottom=.26, wspace=.30)
    panels = [(f"{row['tokens'] / 1e9:g}B", row["bands"]) for row in readouts]
    panels += [(f"{item['tokens'] / 1e9:g}B full-prefix", item["confirmation"]["bands"]) for item in confirmed]
    metrics = [("overall", "Overall"), ("rare_word", "Rare word"), ("sae_low", "SAE 0–2")]
    x = np.arange(len(metrics) * len(panels))
    labels = [name + "\n" + panel for panel, _ in panels for _, name in metrics]
    for axis in (gap, recovery):
        axis.set(xticks=x, xticklabels=labels, xlim=(-.45, len(x) - .55))
        axis.tick_params(axis="x", labelsize=8.5)
        axis.axhline(0, color=GRAY, lw=.8, ls="--")
        for boundary in range(2, len(x) - 1, 3):
            axis.axvline(boundary + .5, color="#dde5ec", lw=.9)
    for i, mode in enumerate(("native", "temperature", "refit")):
        values = [nll_tuple(data[key][mode]["gap"]) for _, data in panels for key, _ in metrics]
        interval(gap, x + .19 * (i - 1), values, COLORS[i], mode.capitalize(), markersize=4.6)
    for i, (mode, label) in enumerate((("temperature_recovery", "Temperature"), ("refit_recovery", "Full refit"))):
        values = [nll_tuple(data[key][mode]) for _, data in panels for key, _ in metrics]
        interval(recovery, x + .18 * (i - .5), values, COLORS[i + 1], label, markersize=4.6)
    gap.set(ylabel="Candidate − A0 (nats/token)", title="A  Held-out gap on identical positions")
    recovery.set(ylabel="Native gap − adjusted gap (nats/token)", title="B  Gap recovered by the readout intervention")
    for ax in (gap, recovery):
        ax.legend(frameon=True, fontsize=8.5, loc="best", ncols=2)
    axes_style((gap, recovery))
    fig.text(.075, .933, "Full-vocabulary readout refit on frozen students", fontsize=20, weight="bold", color=INK)
    fig.text(.075, .875, "Each model gets its own DEV calibration and supervised head fit. Positive recovery means the candidate–A0 gap shrinks.",
             fontsize=10, color=MUTED)
    fig.text(.075, .103, "12,288 scored positions per panel  •  Independent DEV fit and validation  •  95% paired sequence-bootstrap intervals", fontsize=9, color=MUTED)
    note = "Initial panels use the first 128 positions. Full-prefix confirmation samples offsets from disjoint 2,048-token sequences."
    fig.text(.075, .058, note, fontsize=9, color=MUTED)
    save(fig, out / "narrow896_frozen_readout")


def prepare_hifer_tables(analysis, out, audit, domains):
    for filename in ("hifer_native_nll_by_level.csv", "hifer_arxiv_purity_by_topic.csv"):
        source = analysis / filename
        if source.is_file():
            copyfile(source, out / filename)
    levels = [(split, row) for split in ("DEV", "EVAL") if split in audit for row in audit[split]["coverage"]["levels"]]
    common = list(levels[0][1])
    common.remove("histogram_0_to_32")
    with (out / "hifer_level_counts.csv").open("w", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["split", *common, *(f"count_{i}_positions" for i in range(33))])
        writer.writerows((split, *(row[k] for k in common), *row["histogram_0_to_32"]) for split, row in levels)
    if domains:
        with (out / "hifer_arxiv_purity_by_level.csv").open("w", newline="") as sink:
            writer = csv.writer(sink)
            writer.writerow(list(domains["levels"][0]))
            writer.writerows(row.values() for row in domains["levels"])


def report(audit, domains, readouts, confirmed, provenance, out):
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M 北京时间")

    def image(filename, alt):
        source = out / filename
        if source.exists():
            data = base64.b64encode(source.read_bytes()).decode()
            return f'<img src="data:image/png;base64,{data}" alt="{escape(alt)}" width="1440" loading="lazy">'
        return ""

    def downloads(*files):
        links = []
        for filename, name in files:
            source = out / filename
            if source.is_file():
                data = base64.b64encode(source.read_bytes()).decode()
                links.append(f'<a download="{filename}" href="data:text/csv;charset=utf-8;base64,{data}">{escape(name)}</a>')
        return '<div class="downloads">' + ''.join(links) + '</div>'

    def delta(x):
        value = x.get("nll", x.get("delta_nll"))
        return f'{float(value):+.5f} <small>[{float(x["ci_low"]):+.5f}, {float(x["ci_high"]):+.5f}]</small>'

    aggregate = out / "narrow896_heldout_summary.csv"
    summary_table = ""
    if aggregate.is_file():
        with aggregate.open() as source:
            summaries = list(csv.DictReader(source))
        rows = {n: {row["metric"]: row for row in summaries if row["effective_tokens"] == n}
                for n in sorted({row["effective_tokens"] for row in summaries}, key=int)}
        summary_table = ''.join(f'<tr><th>{int(n) / 1e9:g}B</th>' +
            ''.join(f'<td>{delta(row[k])}</td>' for k in ("overall", "rare_word", "sae_low")) + '</tr>'
            for n, row in rows.items())

    low_table = ""
    rare_table = ""
    panels = [(item, "开始 128 位", item["bands"]) for item in readouts]
    panels += [(item, "整段前缀确认", item["confirmation"]["bands"]) for item in confirmed]
    for item, label, mapping in panels:
        row = mapping["sae_low"]
        selected = {name: min(arm["candidate_steps"], key=lambda x: x["dev_nll"])["step"] for name, arm in item["arms"].items()}
        zero = row.get("allow_zero_recovery", row["temperature_recovery"] if not any(selected.values()) else None)
        low_table += f'<tr><th>{item["tokens"] / 1e9:g}B · {label}</th><td>{delta(row["native"]["gap"])}</td>'
        low_table += f'<td>{delta(row["refit"]["gap"])}</td><td>{delta(row["refit_recovery"])}</td>'
        low_table += f'<td>{delta(zero) if zero else "—"}</td><td>{selected["A0"]} / {selected["Narrow896"]}</td></tr>'
        rare = mapping["rare_word"]
        rare_zero = rare.get("allow_zero_recovery", rare["temperature_recovery"] if not any(selected.values()) else None)
        rare_table += f'<tr><th>{item["tokens"] / 1e9:g}B · {label}</th><td>{delta(rare["A0_refit_minus_native"])}</td>'
        rare_table += f'<td>{delta(rare["Narrow896_refit_minus_native"])}</td><td>{delta(rare["refit_recovery"])}</td>'
        rare_table += f'<td>{delta(rare_zero) if rare_zero else "—"}</td></tr>'

    domain_table = ""
    topic_csv = out / "hifer_arxiv_purity_by_topic.csv"
    if topic_csv.is_file():
        with topic_csv.open() as source:
            topic = list(csv.DictReader(source))
        for label in sorted({row["arxiv_topic"] for row in topic}):
            cells = {int(row["depth"]): row for row in topic if row["arxiv_topic"] == label}
            domain_table += f'<tr><th>{escape(label)}</th>'
            for d in LEVELS:
                count = int(cells[d]["eligible_fit_nodes"])
                if count == 0:
                    domain_table += '<td>无样本</td>'
                    continue
                value = float(cells[d]["test_purity"]) * 100
                lo, hi = (float(cells[d][key]) * 100 for key in ("ci_low", "ci_high"))
                domain_table += f'<td>{value:.1f}% <small>n={count}<br>[{lo:.1f}, {hi:.1f}]</small></td>'
            domain_table += '</tr>'

    archive_table = ""
    if provenance:
        for train_tokens, mapping in sorted(provenance["archive_check_by_milestone"].items(), key=lambda row: int(row[0])):
            for metric, label in (("overall", "总体"), ("rare_word", "稀有词"), ("sae_low", "SAE 0–2")):
                archive = mapping[metric]
                archive_table += f'<tr><th>{int(train_tokens) / 1e9:g}B · {label}</th><td>{archive["weights"]:,}</td>'
                archive_table += ''.join(f'<td>{delta(archive[key])}</td>' for key in
                    ("archive_gap", "cpu_native_gap", "cpu_gap_minus_archive_gap")) + '</tr>'
    interval_check = ""
    if archive_table:
        interval_check = f'''<details><summary>确认面板在正式档案中的同位置原生差</summary>
<p>按原始序列 ID、词位编号和下一个 token 对齐。先从正式完整 NLL 档案切片，再与 CPU 原生头比较。</p>
<div class="scroll"><table><thead><tr><th>训练点与指标</th><th>分母</th><th>正式档案切片</th><th>CPU 复算</th><th>CPU 差减正式档案差</th></tr></thead><tbody>{archive_table}</tbody></table></div></details>'''

    original = audit["graph"]["original_drawing_counts"]
    held = audit["EVAL"]["coverage"]
    edges = audit["EVAL"]["edge_replication"]["all_edges"]
    page = f'''<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Narrow896 · 冻结读出与 HIFER 实测</title>
<style>
body{{margin:0;color:#203247;background:#f5f7f9;font:16px/1.65 system-ui,sans-serif}}
main{{max-width:1220px;margin:auto;padding:38px 24px 72px}}
header,section{{margin:0 0 22px;background:white;border:1px solid #dbe3e9;border-radius:12px;padding:26px 29px}}
h1{{font-size:2.3rem;line-height:1.1;margin:0 0 .65em}} h2{{font-size:1.45rem;margin-top:0}}
a{{color:#096e80}} nav a{{margin-right:20px}} p{{max-width:85ch}} small{{color:#51677a;white-space:nowrap}}
img{{width:100%;height:auto;margin:8px 0}} .downloads{{display:flex;flex-wrap:wrap;gap:16px;margin:.75em 0}}
table{{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums;font-size:.92em}}
th,td{{border-bottom:1px solid #dae5ea;padding:.6em .45em;vertical-align:top}} td small{{display:inline-block}}
.scroll{{overflow-x:auto}} summary{{font-weight:600;cursor:pointer}} .accent{{border-left:4px solid #147486;padding-left:16px}}
</style><main>
<header><h1>Narrow896 冻结读出与 HIFER 实测</h1><div>{stamp}生成的离线快照</div>
<nav><a href="#frequency">十档 SAE</a><a href="#readout">冻结主干读出</a><a href="#hifer">HIFER 与主题标签</a></nav></header>
<section id="frequency"><h2>同 token 的完整留出预测</h2>
<p>1,024 条序列各 2,048 个位置。频档来自冻结 DEV 正激活 feature 的 log 频率分位，EVAL 按对应 activation event 个数加权。下表为候选减 A0，单位 nat/token，方括号为同序列配对 95% 区间。</p>
<div class="scroll"><table><thead><tr><th>训练 token</th><th>总体</th><th>稀有词</th><th>SAE 0–2</th></tr></thead><tbody>{summary_table}</tbody></table></div>
{image("narrow896_sae_frequency_nll.png", "三个训练里程碑的 A0 与 Narrow896 十档 NLL 和配对差")}
{downloads(("narrow896_sae_frequency_nll.csv", "十档完整 CSV"), ("narrow896_heldout_summary.csv", "总体、稀有词和低频 CSV"))}
</section>
<section id="readout"><h2>冻结主干后重拟合两臂的词表头</h2>
<p>保留输入词嵌入与主干参数。比较原生头、DEV 温度头与 DEV 调整所有 V×d 个参数的输出头。两臂参数数分别为 155,582,464 与 136,134,656。独立 DEV 验证选择更新步数。表内低频追回量是同一位置上两臂差距的差中差。确认面板使用独立 EVAL 文档的整条 2,048 因果输入，每条均匀抽 128 个评分位。</p>
<p>读出面板与完整留出面板各有自己的分母。只有同一面板的原生差为正且配对区间下界超过 0.001 nat 时，才计算追回比例。</p>
<div class="scroll"><table><thead><tr><th>面板</th><th>原生差</th><th>强制非零重拟合差</th><th>追回量</th><th>允许零步的追回量</th><th>允许零步时 DEV 选择<br>A0 / 候选</th></tr></thead><tbody>{low_table}</tbody></table></div>
{image("narrow896_frozen_readout.png", "相同 EVAL 词位上的原生、温度和全词表头重拟合的差距与追回量")}
{downloads(("narrow896_frozen_readout.csv", "全部逐频档、方法及对照 CSV"))}
<details><summary>稀有词的两臂自身变化</summary><div class="scroll"><table><thead><tr><th>面板</th><th>A0 重拟合−原生</th><th>候选重拟合−原生</th><th>差中差</th><th>允许零步的差中差</th></tr></thead><tbody>{rare_table}</tbody></table></div></details>
{interval_check}
</section>
<section id="hifer"><h2>E16 HIFER 层级、同位置 NLL 与独立标签</h2>
<p class="accent">在 Qwen3-0.6B E16 的原图中，{original['linked']:,}/{original['features']:,} 个 feature 有边，{original['unlinked']:,} 个孤立。完整 EVAL 有 {held['active_features']:,} 个 feature 正激活。五层同时出现占 {100*held['all_five_levels']:.2f}%，文档内保边际期望 {100*held['all_five_levels_independent_within_document']:.2f}%。</p>
<p>边从复合 feature 指向组成元。EVAL 中可检的 {edges['evaluable_edges']:,} 条边有 {edges['reproduced_edges']:,} 条通过原关系判据。L5 为基础组成元，L1 为最深复合，孤立节点单列。领域方面用 arXiv 原始八类标签，每类 64 条 fit 和 64 条 test 文件记录，fit 冻结 feature 主域，test 计算纯度。组内 Gemma Scope 报告使用独立模型、字典和标签面板。</p>
{image("narrow896_hifer_layers.png", "HIFER 五层计数、原生 NLL 配对差和独立 arXiv 标签纯度")}
{downloads(("hifer_level_counts.csv", "逐层正激活及完整 0–32 次直方图 CSV"), ("hifer_native_nll_by_level.csv", "逐层原生 NLL CSV"), ("hifer_arxiv_purity_by_level.csv", "逐层主题纯度 CSV"), ("hifer_arxiv_purity_by_topic.csv", "八主题逐层纯度 CSV"))}
<details><summary>八个 arXiv 主题逐层纯度</summary>
<p>n 是 fit 主域为该主题、且在 fit 至少 8 条文档正激活的冻结 feature 数。方括号是独立 test 文档 bootstrap 区间。</p>
<div class="scroll"><table><thead><tr><th>主题</th><th>L5</th><th>L4</th><th>L3</th><th>L2</th><th>L1</th><th>孤立</th></tr></thead><tbody>{domain_table}</tbody></table></div></details>
</section><section><h2>复算与原始来源</h2>
<ul><li><a href="../../../Projects/small-model-moe/code/replay_narrow896_readout_hifer.sh">复算脚本</a></li>
<li><a href="../../../Projects/small_model/users/ruijunHuang/tree_moe_report/report.md">独立的组内 Gemma Scope 报告</a></li></ul>
</section></main></html>
'''
    destination = out / "narrow896_readout_hifer_audit.html"
    temp = destination.with_suffix(".html.tmp")
    temp.write_text(page, encoding="utf-8")
    temp.replace(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, default=ANALYSIS)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    audit = read(args.analysis / "hifer_overlap_and_native_nll.json")
    domain_path = args.analysis / "hifer_arxiv_purity.json"
    domains = read(domain_path) if domain_path.is_file() else None
    hifer_figure(audit, domains, args.out)
    readouts = [read(path) for path in sorted(args.analysis.glob("readout_*.json"))]
    confirmed = [read(path) for path in sorted((args.analysis / "confirmation").glob("readout_*.json"))]
    provenance_path = args.analysis / "confirmation/confirmation_panel_provenance.json"
    provenance = read(provenance_path) if provenance_path.is_file() else None
    refined = {item["tokens"]: item for item in confirmed}
    readouts = [refined.get(item["tokens"], item) for item in readouts]
    if readouts:
        refit_table(readouts, confirmed, args.out)
        readout_figure(readouts, confirmed, args.out)
    prepare_hifer_tables(args.analysis, args.out, audit, domains)
    report(audit, domains, readouts, confirmed, provenance, args.out)


if __name__ == "__main__":
    main()
