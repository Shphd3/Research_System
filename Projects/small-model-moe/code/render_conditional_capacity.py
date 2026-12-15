"""Write a standalone Chinese report from durable experiment evidence."""

import argparse
import base64
from datetime import datetime, timedelta, timezone
from html import escape
import json
import math
import os
from pathlib import Path
import re
import tempfile


SYSTEM = Path(__file__).resolve().parents[3]
OUTPUT = SYSTEM / "daily_research_reports/1129/meeting_report/narrow896_shared_fine.html"
POINTS = (500_000_000, 1_000_000_000, 3_000_000_000)
BEIJING = timezone(timedelta(hours=8))
A0_SMALL_VALIDATION = Path("/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/runs/formal/validation.jsonl")


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def recent_metrics(path, limit=50):
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(size - 2**21, 0))
            raw = stream.read().split(b"\n")
    except FileNotFoundError:
        return []
    rows = []
    for line in raw[int(size > 2**21):-1]:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[-limit:] if limit is not None else rows


def local_time(timestamp):
    utc = datetime.fromtimestamp(timestamp, timezone.utc)
    return f'{utc.astimezone(BEIJING):%Y-%m-%d %H:%M:%S} 北京时间（{utc:%m-%d %H:%M:%S} UTC）'


def reference_link(path, title, output):
    return f'<a href="{escape(os.path.relpath(path, output.parent), quote=True)}">{escape(title)}</a>'


def collect(experiment):
    run = experiment / "runs/formal"
    metrics_path = run / "metrics.jsonl"
    rows = recent_metrics(metrics_path)
    current = rows[-1] if rows else {}
    receipts = sorted((experiment / "acp_receipts").glob("submit-*.json"))
    submitted = read_json(receipts[-1]) if receipts else {}
    job_match = re.search(r"\bpt-[a-z0-9]+\b", submitted.get("raw_output", ""))
    status = read_json(experiment / "evidence/platform_latest.json") or read_json(experiment / "evidence/initial_platform.json")
    device_lines = []
    for log in (experiment / "runs/coord/formal").glob("node-*.log"):
        with log.open() as stream:
            for line in list(stream.readline() for _ in range(8)):
                if line.startswith("GPU "):
                    device_lines.append(line.strip())
    device_ids = {re.search(r"UUID: (GPU-[0-9a-f-]+)", line).group(1) for line in device_lines
                  if re.search(r"UUID: (GPU-[0-9a-f-]+)", line)}
    pointer = read_json(run / "latest_checkpoint.json")
    checkpoint_path = run / pointer["path"] if pointer.get("path") else None
    manifest = read_json(checkpoint_path / "manifest.json") if checkpoint_path else {}
    try:
        checkpoint_valid = manifest.get("complete") and all(
            (checkpoint_path / item["path"]).stat().st_size == item["size_bytes"] for item in manifest["files"]
        )
    except FileNotFoundError:
        checkpoint_valid = False
    rate = sum(row["effective_tokens_per_update"] for row in rows) / sum(row["step_seconds"] for row in rows) if rows else None
    completion = read_json(run / "completion.json")
    resume = all(read_json(run / f"restored_rank_{rank:05d}.json").get("RNG_exact") for rank in range(4))
    startup = read_json(run / "startup_gate.json")
    startup_tokens = startup.get("effective_tokens", 0)
    elapsed = current.get("elapsed_seconds")
    rate_end_to_end = ((current["tokens_seen"] - startup_tokens) / elapsed
                       if resume and elapsed and current["tokens_seen"] > startup_tokens else None)
    if completion.get("status") == "COMPLETE":
        label = "达到 500 亿有效 token"
    elif status.get("state") in {"FAILED", "CANCELLED", "SUSPENDED", "SUCCEEDED"}:
        label = f'平台状态 {status["state"]}'
    elif resume and current.get("optimizer_step", 0) > 3:
        label = "同轨恢复后训练已推进"
    elif rows:
        label = "已记录真实训练更新"
    elif device_ids:
        label = "已看到实际 GPU"
    else:
        label = f'平台状态 {status.get("state", "等待平台读数")}' if job_match else "等待提交"
    return dict(run=run, rows=rows, current=current, rate=rate, rate_end_to_end=rate_end_to_end,
                device_ids=device_ids, startup=startup,
                label=label, job=job_match.group(0) if job_match else "—", resume=resume,
                status=status, receipt=receipts[-1] if receipts else None,
                metrics_timestamp=metrics_path.stat().st_mtime if rows else None,
                checkpoint=manifest if checkpoint_valid else {}, checkpoint_path=checkpoint_path)


def evals_by_tokens(run):
    return {row["tokens"]: row for f in run.glob("eval_*.json") if (row := read_json(f)).get("tokens")}


def latest_pair(run):
    measurements = evals_by_tokens(run)
    for tokens in reversed(POINTS):
        pair = measurements.get(tokens, {}).get("paired_a0", {})
        if pair.get("status") == "PAIRED":
            return tokens, pair["comparisons"]
    return None


def latest_common_readout(run):
    measured = latest_pair(run)
    if measured is None:
        return "真实窄模型的 1,024 序列正式配对尚未产生读数。"
    tokens, comparisons = measured
    overall, rare = comparisons["overall"], comparisons["rare_word"]
    return (f'<strong>{tokens / 1e9:g}B 共同 EVAL。</strong> 候选减 A0 的总体 NLL '
            f'{overall["delta_nll"]:+.4f} [{overall["ci_low"]:+.4f}, {overall["ci_high"]:+.4f}]，'
            f'稀有词 NLL {rare["delta_nll"]:+.4f} [{rare["ci_low"]:+.4f}, {rare["ci_high"]:+.4f}]。')


def interval_chart(run):
    measured = latest_pair(run)
    if measured is None:
        return ""
    tokens, comparisons = measured
    names = (("总体", "overall"), ("稀有词", "rare_word"), ("低频 SAE", "sae_low"))
    rows = [(label, comparisons[key]) for label, key in names]
    furthest = max(abs(values[key]) for _, values in rows for key in ("ci_low", "ci_high", "delta_nll"))
    unit = 10 ** math.floor(math.log10(max(furthest, .001)))
    limit = next(unit * factor for factor in (1, 2, 5, 10) if unit * factor >= furthest * 1.004)

    def position(value):
        return (value / limit + 1) * 50

    lines = []
    for name, value in rows:
        low, mid, high = (value[key] for key in ("ci_low", "delta_nll", "ci_high"))
        start, end = position(low), position(high)
        lines.append(f'<div class="interval-row"><strong>{name}</strong>'
                     f'<div class="interval-track" aria-hidden="true">'
                     f'<span class="interval-bar" style="left:{start:.3f}%;width:{end - start:.3f}%"></span>'
                     f'<span class="interval-point" style="left:{position(mid):.3f}%"></span></div>'
                     f'<span class="interval-value">{mid:+.4f} [{low:+.4f}, {high:+.4f}]</span></div>')
    digits = max(3, 1 - math.floor(math.log10(limit)))
    ticks = "".join(f"<span>{value:+.{digits}f}</span>" if value else "<span>0</span>"
                    for value in (-limit, -limit / 2, 0, limit / 2, limit))
    return (f'<figure class="nll-intervals"><figcaption>{tokens / 1e9:g}B 留出质量差 · 候选减 A0，单位 nat</figcaption>'
            + "".join(lines) + f'<div class="interval-row interval-axis" aria-hidden="true"><span></span>'
            f'<div class="interval-ticks">{ticks}</div><span></span></div>'
            '<p class="note">点为配对目标的 NLL 差，线为 95% 序列配对重抽区间。低频 SAE 按各位置的 0–2 档激活事件数加权。</p></figure>')


def eval_section(experiment, run):
    reference = read_json(experiment / "evidence/a0_exact_evals.json")
    evaluations = evals_by_tokens(run)
    lines = []
    first = None
    prior = None
    threshold = reference.get(str(POINTS[1]), {}).get("nll", {})
    for tokens in POINTS:
        a0 = reference.get(str(tokens), {}).get("nll", {})
        record = evaluations.get(tokens, {})
        paired = record.get("paired_a0", {}).get("comparisons", {})
        columns = [f"{tokens / 1e9:g}B"]
        for name in ("overall", "rare_word"):
            columns.append(f"{a0[name]:.5f}" if name in a0 else "—")
            if name in paired:
                c = paired[name]
                columns.append(f'{c["candidate_nll"]:.5f}')
                columns.append(f'{c["delta_nll"]:+.5f} [{c["ci_low"]:+.5f}, {c["ci_high"]:+.5f}]')
            else:
                columns.extend(["待测", "—"])
        if paired and threshold:
            if first is None and all(paired[key]["candidate_nll"] <= threshold[key] for key in ("overall", "rare_word")):
                first = (prior, tokens)
            prior = tokens
        lines.append("<tr>" + "".join(f"<td>{value}</td>" for value in columns) + "</tr>")
    if first:
        attainment = f"在共同网格首次观察到候选双项达标的点是 {first[1] / 1e9:g}B。"
        if first[0] is not None:
            attainment += f"前一共同观测点 {first[0] / 1e9:g}B 未同时达标。网格间可能有波动。"
    else:
        attainment = f"到最近共同实测点 {prior / 1e9:g}B，候选尚未观测到同时达到两项阈值。" if prior else "候选的共同评估点尚无读数。"
    return f"""<div class="table-wrap"><table><thead><tr><th>训练量</th><th>A0 总体</th><th>候选总体</th><th>总体 Δ NLL [95% CI]</th><th>A0 稀有词</th><th>候选稀有词</th><th>稀有词 Δ NLL [95% CI]</th></tr></thead><tbody>{''.join(lines)}</tbody></table></div>
    <p>{attainment} 数据效率以同一评估网格上的达标 token 比较。</p>
    <p class="note">每点同 1,024 条序列、2,097,152 个有效目标，稀有词分母为 428,104 个目标。区间按序列配对重抽，A0 3B 逐位置参考存为 float16。</p>"""


def small_validation_section(run):
    def point(path):
        return next((row for row in recent_metrics(path, limit=None) if row.get("optimizer_step") == 1000
                     and row.get("tokens_seen") == 262_144_000 and row.get("valid_tokens") == 65_536), {})

    historical = point(A0_SMALL_VALIDATION)
    candidate = point(run / "validation.jsonl")
    old = f'{historical["lm_loss"]:.5f}' if historical else "待核验"
    new = f'{candidate["lm_loss"]:.5f}' if candidate else "待测"
    delta = f'，候选减 A0 为 {candidate["lm_loss"] - historical["lm_loss"]:+.5f}' if candidate and historical else ""
    return f'<p class="note">常规短验证单列。第 1,000 步（262,144,000 有效训练目标）固定 32 条序列、65,536 个目标，A0 总体 NLL {old}，候选 {new}{delta}。</p>'


def synthetic_section(experiment):
    root = experiment / "synthetic"
    shown = read_json(root / "summary.json")
    if not shown:
        return "<p>合成运行进行中。</p>"
    plotted = root / "synthetic_curves.png"
    image = base64.b64encode(plotted.read_bytes()).decode() if plotted.is_file() else ""
    fig = f'<img alt="合成数据总体及尾部超额误差的样本曲线" src="data:image/png;base64,{image}">' if image else ""
    mixed = ""
    if (root / "mixed_summary.json").is_file():
        mixed = "<p>混合真相下，每档一半技能可复用、一半随上下文翻号。2,048 样本时，只用训练数据交叉验证挑出交互技能的方案 22/24 双项过线，全私有 12/24，同规模随机挑选 1/24。相对全私有，尾误差平均改善 0.0333，配对区间 [0.0215, 0.0415]。</p>"
    return f"""<p>同一个预测规则跨四个上下文复用时，共享模型以 1,024 样本达到双阈值，逐格私有模型需 4,096 样本（24 个种子的首次达标中位数）。同容量的等频错配在 8,192 样本内 0/24 达标。真实规则随上下文翻转时，私有模型 24/24 达标，共享模型 0/24。</p>
    {fig}<p class="note">训练噪声标准差 0.5。总体和尾部的归一化超额 MSE 均须 ≤0.10，尾部训练质量占比 20%。稠密加性读出用了同一设计矩阵，检验了共享模型的等价实现。</p>{mixed}"""


def width_budget_section(experiment):
    path = experiment / "synthetic/width_budget/summary.json"
    measured = read_json(path)
    if not measured:
        return ""
    shared = measured["comparisons"]["shared_output_with_fine_residual"]
    high_rank = measured["comparisons"]["distinct_coarse_output_subspaces"]
    narrow, wide = shared["narrow18"], shared["wide8"]
    blocked = high_rank["narrow18"]
    return f"""<section><h2>同 1,280 参数，宽主干还是多专家？</h2><p>固定 8 维输入和 16 维输出，两臂收到相同前缀条件。宽 16、8 专家对窄 8、18 专家。每次只调用一个专家，并用有噪训练样本学习共享输出头。两臂线性乘加分别为 384 和 192。</p>
    <div class="table-wrap"><table><thead><tr><th>真实条件</th><th>宽 16 · 8 专家</th><th>窄 8 · 18 专家</th></tr></thead><tbody>
    <tr><td>输出秩 8，8% 能量来自细类差异</td><td>2/24 在 2,048 首次过线，22/24 在 4,096</td><td>{narrow["first_grid_counts"]["1024"]}/24 在 1,024 首次双项过线</td></tr>
    <tr><td>输出秩 16，同粗类共享映射</td><td>23/24 在 512 首次过线，1/24 在 1,024</td><td>{blocked["total_pass"]}/24 在 8,192 样本内过线</td></tr>
    </tbody></table></div><p class="note">配对种子 24 个。总体和尾部的无噪归一化超额误差均须 ≤0.10。秩 8 真相里宽粗臂的总体人口误差下界 {wide["floor_overall_mean"]:.2f} 来自细类差异。秩 16 真相里，两种窄臂的总体下界都是 {blocked["floor_overall_mean"]:.3f}。宽–细和窄–粗消融另见原表。</p></section>"""


def representation_section(experiment):
    root = experiment / "representation"
    frozen = read_json(root / "frozen_routing.json")
    e16_routing = read_json(root / "e16_frozen_routing.json")
    same_two_historical = read_json(root / "frozen_routing_both_positive.json")
    same_two_e16 = read_json(root / "e16_frozen_routing_both_positive.json")
    teacher = read_json(root / "e16_finite_transfer.json")
    time_probe = read_json(root / "a0_two_hop_time.json")
    tail_probe = read_json(root / "a0_two_hop_teacher_tail.json")
    native = read_json(root / "hd4_native_finite_transfer.json")
    confirm = read_json(root / "hd4_native_confirm_finite_transfer.json")
    panels = []
    if frozen:
        panels.append("""<h3>Qwen3.5-2B 冻结历史树</h3><p>同样最多选两片叶，放开父限制后，隐藏低频能量覆盖从 36.01% 升至 44.69%，差 +8.67 个百分点，配对 95% 区间 [7.95, 9.41]。保留单叶及叶组合调用负载的乱配也提升 8.48 个百分点。实际增量减乱配增量为 +0.19 个百分点，区间 [−0.54, 0.95]。</p><p class="note">文档去重后 1,009 篇，其中 1,008 篇有尾部位置，共 15,309 个位置。两种策略自身都优于其乱配。放宽的边际增量是否来自有益的特征归属，目前未分辨。</p>""")
        if same_two_historical:
            gap = same_two_historical["gap_above_null"]
            panels.append(f'<p class="note">看到总体结果后，另限制两边在同一位置都调两个正票叶。保留 {same_two_historical["retained_positions"]:,} 个位置和 {same_two_historical["retained_sequences"]} 篇文档，占原位置 34.4%。实际增量高于组内负载对照 {100 * gap["mean"]:.2f} 个百分点 [{100 * gap["ci_low"]:.2f}, {100 * gap["ci_high"]:.2f}]。</p>')
    if e16_routing:
        excess = e16_routing["gap_above_matched_null"]
        panels.append(f'<h3>本轮离线教师 · Qwen3-0.6B Base E16 L27</h3><p>同样最多选两片叶，隐藏低频能量覆盖从 {100 * e16_routing["one_parent"]["mean"]:.2f}% 到 {100 * e16_routing["free"]["mean"]:.2f}%。保负载乱配增 {100 * e16_routing["matched_null_gap"]["mean"]:.2f} 个百分点。实际增量再超出 {100 * excess["mean"]:.2f} 个百分点 [{100 * excess["ci_low"]:.2f}, {100 * excess["ci_high"]:.2f}]。</p><p class="note">256 条 EVAL 序列，{e16_routing["eligible_positions"]:,} 个含尾部位置。使用同一教师的非尾激活为可见线索。两面板使用不同字典、位置和能量分母。</p>')
        if same_two_e16:
            gap = same_two_e16["gap_above_null"]
            panels.append(f'<p class="note">限制两边均实际调两个正票叶后，仍有 {same_two_e16["retained_positions"]:,} 个位置和 {same_two_e16["retained_sequences"]} 条序列，净增量 {100 * gap["mean"]:.2f} 个百分点 [{100 * gap["ci_low"]:.2f}, {100 * gap["ci_high"]:.2f}]。</p>')
    if teacher:
        teacher_rows = []
        for item in teacher.get("full_step", []):
            teacher_rows.append(f'<li>{escape(item["pair"])}，冻结读出 Δ CE {item["gain"]:+.5f} '
                                f'[{item["low"]:+.5f}, {item["high"]:+.5f}]（{item["targets"]:,} 个目标）</li>')
        panels.append("<h3>E16 特征组的双向更新</h3><p>一次预选尾特征对。用独立 DEV 更新与 EVAL 位置比较同一冻结表征的稀有词二分类读出，正值表示 CE 下降。两向余量可能不同。</p><details><summary>等长完整步与序列配对区间</summary><ul>" + "".join(teacher_rows) + "</ul></details>")
        paired = teacher.get("paired_cross_minus_random_on_b", [])
        if paired:
            details = "。".join(f'步长 {arm["parameter_l2"]:g} 为 {arm["mean"]:+.5f} [{arm["low"]:+.5f}, {arm["high"]:+.5f}]'
                                for arm in paired)
            panels.append(f'<p class="note">在完全相同的 B 位置直接比较跨父和近邻乱配增益，{details}。频率和父接收率仍有匹配差距。</p>')
    if time_probe:
        result = time_probe["changes"][-1]["delta_correlation"]
        last = time_probe["states"][-1]["holdout_margin_association"]
        acc = "／".join(f'{100 * state["native_pair_choice_accuracy"]:.1f}%' for state in time_probe["states"])
        panels.append(f'<h3>A0 三时点双跳任务</h3><p>在 32 个未见双跳背景上，52.4M→524.3M 的普通任务方向分数变化与原生两答案正确边际变化的相关 r={result["r"]:+.2f}，题族配对区间 [{result["ci_low"]:+.2f}, {result["ci_high"]:+.2f}]。524.3M 截面为反向关联，r={last["r"]:+.3f} [{last["ci_low"]:+.3f}, {last["ci_high"]:+.3f}]。三时点原生两选准确率为 {acc}，当前题族未见稳定学习改善。</p>')
    if tail_probe and tail_probe.get("status") == "MEASURED":
        feature = tail_probe["choices"]["teacher_tail"]
        readout = tail_probe["state_measurements"][-1]["measurements"]["teacher_tail"]
        last_delta = tail_probe["changes"][-1]["comparison"]["teacher_tail"]
        panels.append(f'<p class="note">用同题的 Qwen3-0.6B/E16 尾码 {feature["feature"]} 重做。用建构集定义方向和拟合，最新学生时点的教师信号有 {readout["teacher_heldout_backgrounds"]} 个留出背景支持，读出相关 {readout["teacher_readout"]["r"]:+.2f}。跨首末两时点，与原生任务正确边际变化的相关 {last_delta["r"]:+.2f} [{last_delta["ci_low"]:+.2f}, {last_delta["ci_high"]:+.2f}]。</p>')
    if native:
        row = native["paired_cross_minus_random_on_b"][-1]
        panels.append(f'<h3>HD4-T 第 2,000 步共享根</h3><p>在历史原生路由下局部扰动末层共享根 down 的 128 列，使用完整词表交叉熵。目标 B 的跨父减近邻乱配增益为 {row["mean"]:+.5f} [{row["low"]:+.5f}, {row["high"]:+.5f}]，16 条序列重新配对抽样。</p>')
    if confirm:
        row = confirm["paired_cross_minus_random_on_b"][-1]
        own = next(row for row in confirm["full_step"] if row["pair"] == "B→B")
        panels.append(f'<p class="note">独立复核保留同一 DEV 更新，排除先导四组的 EVAL 序列。B 的 {own["sequences"]} 条新序列上，B→B 增益 {own["gain"]:+.5f} [{own["low"]:+.5f}, {own["high"]:+.5f}]，跨父减乱配 {row["mean"]:+.5f} [{row["low"]:+.5f}, {row["high"]:+.5f}]。</p>')
    if not panels:
        return "<p>历史表征复核进行中。</p>"
    return "".join(panels)


def a0_projection_section(experiment):
    root = experiment / "representation"
    projection = read_json(root / "a0_500m_frozen_projection.json")
    if not projection:
        return ""
    pca = projection["results"]["PCA_896"]
    overall = pca["band_nll"]["overall"]
    tail = pca["band_nll"]["rare_word"]
    scale = read_json(root / "a0_500m_projection_scale_controls.json")
    scale_note = ""
    if scale:
        rank = scale["results"]["full_rank_scalar_896_over_1024"]["compared_to_original"]
        normalized = [score["compared_to_original"]["rare_word"]["delta_nll"] for key, score in scale["results"].items()
                      if key.endswith("expected_scale_restored")]
        scale_note = (f'<p class="note">事后尺度控制在同一冻结面板进行。仅把完整秩 h 乘 0.875，总体和稀有词 Δ NLL 分别为 '
                      f'{rank["overall"]["delta_nll"]:+.4f} 和 {rank["rare_word"]["delta_nll"]:+.4f}。'
                      f'对三个随机投影恢复期望 logit 尺度后，稀有词差值范围 {min(normalized):+.4f} 至 {max(normalized):+.4f}。</p>')
    return (f'<section><h2>冻结 A0 的真实输出秩</h2><p>在历史 A0 0.5B 上，仅用 DEV 未中心化二阶矩学习主方向，'
            f'冻结词表头，移除最终残差中的最弱128维。EVAL 保留 {100 * pca["energy_retained"]["eval_total"]:.2f}% 能量，'
            f'总体 Δ NLL {overall["delta_nll"]:+.4f} [{overall["ci_low"]:+.4f}, {overall["ci_high"]:+.4f}]，'
            f'稀有词 {tail["delta_nll"]:+.4f} [{tail["ci_low"]:+.4f}, {tail["ci_high"]:+.4f}]。'
            f'固定64序列、{overall["before_weight"]:,}预测目标，稀有词分母 {tail["before_weight"]:,}。'
            f'这是旧权重一次投影的瞬时损失。</p>{scale_note}</section>')


def actual_routes(experiment):
    root = experiment / "representation"
    reports = [read_json(path) for path in sorted(root.glob("candidate_routes_step_*.json"))]
    reports = [report for report in reports if report]
    if not reports:
        return ""
    rows = []
    for report in reports:
        for layer, statistics in report["detail_by_context"].items():
            rows.append(f'<tr><td>{report["step"]:,}</td><td>{layer}</td><td>{statistics["assignment_weighted_effective_contexts"]:.2f}</td><td>{statistics["shuffle_assignment_weighted_effective_contexts"]:.2f}</td></tr>')
    return f'<details><summary>实际调用的粗细专家联合分布</summary><div class="table-wrap"><table><thead><tr><th>存档步</th><th>层索引</th><th>每细专家的有效粗专家数</th><th>同偏移等负载乱配</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div><p class="note">在同一 32 条留出序列的 256 token 前缀上读取命中项。数值按细专家流量加权。联合调用量化的是访问分布。</p></details>'


def render(experiment, output):
    evidence = collect(experiment)
    current, checkpoint = evidence["current"], evidence["checkpoint"]
    checkpoint_html = reference_link(evidence["checkpoint_path"] / "manifest.json", f'第 {checkpoint["optimizer_step"]:,} 步 · {checkpoint["tokens_seen"]:,} tokens', output) if checkpoint else "待核验"
    loss = f'{current["lm_loss"]:.5f}' if current and math.isfinite(current["lm_loss"]) else "待观测"
    amount = f'{current["tokens_seen"]:,}' if current else "待观测"
    pace = f'{evidence["rate"]:,.0f} tok/s' if evidence["rate"] else "待观测"
    wall_pace = f'{evidence["rate_end_to_end"]:,.0f} tok/s' if evidence["rate_end_to_end"] else "待观测"
    devices = len(evidence["device_ids"])
    gpu_label = f"已见 {devices} 张完整 H100 80GB HBM3" if devices else "配置 2×2 H100，实际设备待核验"
    root = evidence["run"]
    last_time = local_time(evidence["metrics_timestamp"]) if evidence["metrics_timestamp"] else "待观测"
    eta = ""
    if evidence["rate_end_to_end"] and evidence["status"].get("state") == "RUNNING" and datetime.now().timestamp() - evidence["metrics_timestamp"] < 300:
        future = [(milestone, local_time(evidence["metrics_timestamp"] + (milestone - current["tokens_seen"]) / evidence["rate_end_to_end"]))
                  for milestone in POINTS[:2] if milestone > current["tokens_seen"]]
        if future:
            eta = "按恢复段端到端均速，预计到达 " + "，".join(f"{milestone / 1e9:g}B 为 {time}" for milestone, time in future) + "。完整评估稍后写入。"
    files = {
        "协议": SYSTEM / "research/small-model-moe/main/experiments/01_conditional_capacity/E01_narrow896_shared_fine/protocol_cn.md",
        "运行日志": experiment / "runs/coord/formal/node-0.log",
        "训练指标": root / "metrics.jsonl",
        "完整配对评估参照": experiment / "evidence/a0_exact_evals.json",
        "合成逐种子数据": experiment / "synthetic/per_seed_curves.csv",
        "等储存预算含双消融": experiment / "synthetic/width_budget/summary.json",
        "冻结 A0 词表头投影": experiment / "representation/a0_500m_frozen_projection.json",
        "冻结 A0 事后尺度控制": experiment / "representation/a0_500m_projection_scale_controls.json",
        "冻结路由结果": experiment / "representation/frozen_routing.json",
        "2B 同调用数敏感性": experiment / "representation/frozen_routing_both_positive.json",
        "0.6B E16 冻结路由": experiment / "representation/e16_frozen_routing.json",
        "0.6B 同调用数敏感性": experiment / "representation/e16_frozen_routing_both_positive.json",
        "E16 有限更新": experiment / "representation/e16_finite_transfer.json",
        "双跳题逐时点读出": experiment / "representation/a0_two_hop_time.json",
        "HD4-T 共享根有限更新": experiment / "representation/hd4_native_finite_transfer.json",
        "HD4-T 共享根独立复核": experiment / "representation/hd4_native_confirm_finite_transfer.json",
        "教师尾码双跳读出": experiment / "representation/a0_two_hop_teacher_tail.json",
    }
    if evidence["receipt"]:
        files["提交回执"] = evidence["receipt"]
    measured = latest_pair(root)
    if measured is not None:
        tokens, _ = measured
        evaluation = next(f for f in root.glob("eval_*.json") if read_json(f).get("tokens") == tokens)
        files["最新正式配对评估"] = evaluation
        stage = read_json(evaluation)["step"]
        files["同存档实际调用矩阵"] = experiment / f"representation/candidate_routes_step_{stage:08d}.json"
    links = " · ".join(reference_link(path, title, output) for title, path in files.items() if path.is_file())
    report_time = local_time(datetime.now(timezone.utc).timestamp())
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="90">
<title>小模型 MoE · 公共宽度与长尾复用</title><style>
:root{{color-scheme:light;--ink:#16312f;--accent:#176654;--sub:#476461;--line:#d8e2dd;--white:#fff;--paper:#f3f7f3}}*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.74 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}}main{{max-width:1080px;margin:auto;padding:26px 24px 50px}}header{{padding:35px 0 16px}}h1{{font-size:clamp(30px,5vw,52px);letter-spacing:-.045em;line-height:1.22;margin:0 0 14px}}h2{{font-size:23px;line-height:1.4;margin:0 0 12px}}h3{{font-size:17px;margin:18px 0 6px}}p{{margin:0 0 12px}}section{{background:var(--white);border:1px solid var(--line);border-radius:16px;margin:18px 0;padding:23px}}.lede{{color:var(--sub);font-size:17px;max-width:790px}}.note,footer{{color:var(--sub);font-size:14px}}a{{color:#0c6855;text-decoration-thickness:1px;text-underline-offset:3px}}.stats{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 16px;margin:14px 0}}.stats div{{background:#ecf4ef;padding:13px 14px;border-radius:10px;min-width:0}}.stats dt{{color:var(--sub);font-size:13px}}.stats dd{{margin:3px 0 0;font-size:20px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}}th,td{{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}img{{display:block;max-width:100%;height:auto;margin:12px auto 22px}}@media(max-width:650px){{main{{padding:16px 12px}}section{{padding:17px}}.stats{{grid-template-columns:repeat(2,minmax(0,1fr))}}.stats dd{{font-size:16px}}}}
.routing{{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin:15px 0}}.routing .box,.routing .pools span{{border:1px solid var(--line);background:#ecf4ef;border-radius:8px;padding:7px 11px;font-size:14px}}.routing .pools{{display:grid;gap:5px}}.routing b{{color:var(--sub)}}details{{margin:6px 0 15px}}summary{{cursor:pointer}}
.nll-intervals{{background:#f3f7f3;border:1px solid var(--line);margin:10px 0 16px;padding:14px 18px;border-radius:9px}}.nll-intervals figcaption{{font-weight:640;margin-bottom:7px}}.interval-row{{display:grid;grid-template-columns:88px minmax(120px,1fr) 215px;gap:11px;align-items:center;min-height:30px;font-size:13px}}.interval-track{{position:relative;height:30px}}.interval-track::before{{content:"";position:absolute;left:50%;height:100%;border-left:1px dashed #57766f}}.interval-bar,.interval-point{{position:absolute;top:50%;background:var(--accent);transform:translateY(-50%)}}.interval-bar{{height:3px;min-width:1px;border-radius:2px}}.interval-point{{width:8px;height:8px;border-radius:50%;transform:translate(-50%,-50%)}}.interval-ticks{{display:flex;justify-content:space-between;color:var(--sub);font-size:11px}}.interval-value{{font-variant-numeric:tabular-nums}}.interval-axis{{min-height:20px}}@media(max-width:650px){{.nll-intervals{{padding:12px}}.interval-row{{grid-template-columns:62px minmax(100px,1fr);gap:2px 8px}}.interval-value{{grid-column:2;padding-bottom:3px}}}}
</style></head><body><main>
<header><h1>少一点公共宽度，多一些窄专家</h1><p class="lede">在总参数近似固定的小模型里，用相同总体和稀有词质量所需的训练 token，检验跨上下文复用能否改善长尾学习。</p></header>
<section><h2>本轮认识更新</h2><p>等参数线性模型里，公共输出空间容得下任务信号时，可以把预算换成更细的专家。任务需要更高的公共输出秩时，窄模型遇到误差下界。两边都实际调用两片叶的子集中，两个冻结面板都显示超出负载对照的跨父可读性。原生有限更新尚未选出可靠的合学边。</p></section>
<section><h2>一分钟组会</h2><ol><li>{latest_common_readout(root)}</li><li>等储存的线性合成里，秩 8 真相下窄多专家和宽少专家首次达标的常见网格为 1,024 与 4,096。真实输出秩升到 16 时，窄两臂 0/24 过线。</li><li>两边实际都调两叶时，0.6B 与历史 2B 的覆盖增量比保负载对照多 2.81 和 3.17 个百分点。2B 敏感性保留 34.4% 的位置。原生有限更新还未筛出可靠合学边。</li></ol></section>
<section><h2>假设与反证</h2><p>当前前缀可分辨上下文，且不同上下文要求的是相近的预测规则时，累积的稀有样本可以共用参数。竞争解释是条件改变了正确输出，或窄化删除了后续共同需要的信息。</p><p>四组正交输出的秩算例中，公共宽 4 的归一化最小误差为 0.75，四个各宽 4 的条件解码器直接写入同一 16 维输出时误差为 0。若再经过同一宽 4 公共解码器，0.75 的下界仍成立。LM 最后的词表头依然受公共残差宽度约束。</p></section>
{width_budget_section(experiment)}
<section><h2>共享估计的合成数据效率</h2>{synthetic_section(experiment)}</section>
<section><h2>冻结表征与读出</h2>{representation_section(experiment)}</section>
{a0_projection_section(experiment)}
<section><h2>真实训练 · Narrow896-SharedFine</h2><p>8 层修订模型把残差从 1,024 缩到 896，把每层 8 个 1,536 宽专家换为 16 个 960 宽专家。浅四层全池选 4。深四层分两池，实际计算命中项。教师仅用于离线分析。</p>
<div class="routing" aria-label="深层路由由同一学生前缀产生 16 个分数，两池并行选取并联合归一后写回"><span class="box">学生前缀 h</span><b>→</b><span class="box">同一组 16 logits</span><b>→</b><div class="pools"><span>粗池 · 4 选 1</span><span>细池 · 12 选 3</span></div><b>→</b><span class="box">四项联合归一 → 写回 896 维</span></div>
<p class="note">两个池分别筛选，任一粗专家均可与任一细专家同场调用。总参数增 0.52%，每 token 线性前向 MAC 减 6.61%。</p>
<p class="note">先完成共享与冲突的合成比较，11 月 29 日 01:50 北京时间提交冻结的正式作业。等储存宽度交换、HD4-T 原生损失独立复核和冻结 A0 投影均在训练运行期间完成，用来解释结果和确定下一项消融。</p>
<p><strong>{escape(evidence['label'])}</strong> · {escape(evidence['job'])} · share-cluster Reserved · {gpu_label}</p>
<dl class="stats"><div><dt>累计有效 token</dt><dd>{amount}</dd></div><div><dt>最近训练 NLL · nat</dt><dd>{loss}</dd></div><div><dt>恢复段端到端吞吐</dt><dd>{wall_pace}</dd></div></dl>
<p>最近完整存档 · {checkpoint_html}。{'四 rank 已恢复各自的 RNG 与数据位置。' if evidence['resume'] else '恢复进度以四 rank 持久记录为准。'}</p>
<p class="note">有效 token 上限 50B。最新指标时间 {last_time}。近 {len(evidence['rows'])} 次纯更新计算吞吐 {pace}。恢复段端到端含本段读取与记录开销，不计分配和初始启动。{eta}</p>
<h3>对齐 A0 留出质量</h3>{interval_chart(root)}{eval_section(experiment, root)}{small_validation_section(root)}{actual_routes(experiment)}</section>
<section><h2>什么结果会改变判断</h2><p>如果同 token 的总体 NLL 守住、稀有词 NLL 提前达标，就推进同宽平坦路由对照，区分宽度与跨父路由的贡献。如果尾部改善伴随总体下降，就查公共瓶颈与真实有效负载。如果方向收益不能跨题或超过匹配乱配，就把它保留为局部诊断，不用它分配新模型的专家。</p></section>
<footer><p>快照生成于 {report_time}。页面每 90 秒读取新快照。</p><p>{links}</p></footer>
</main></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as temporary:
        temporary.write(page)
        name = temporary.name
    os.chmod(name, 0o644)
    Path(name).replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(args.experiment.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
