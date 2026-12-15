"""Update the short causal report from verified, durable result artifacts."""
import csv
import json
from pathlib import Path

OUT = Path("/data/250010109/MoE_Router/experiments/1130_hd4_causal_followup")
SHUFFLED = OUT/"runs/formal/Qwen-HD4-Oracle"
HANDOFF = OUT/"runs/handoff"


def load(name):
    p = OUT/name
    return json.loads(p.read_text()) if p.is_file() else None


def read_csv(name):
    p = OUT/name
    if p.is_file():
        with p.open() as h:
            return list(csv.DictReader(h))
    return []


def interval(row, digits=4):
    return f"{float(row['point']):.{digits}f} [{float(row['ci_lo']):.{digits}f}, {float(row['ci_hi']):.{digits}f}]"


def training_status(path):
    f = path/"metrics.jsonl"
    if not f.is_file():
        return None
    with f.open("rb") as h:
        h.seek(max(0,f.stat().st_size-75_000))
        for line in reversed(h.read().splitlines()):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue


def main():
    branch = read_csv("branch_causal_interventions.csv")
    def b(t,sl,metric,arm):
        return next(x for x in branch if
            (int(x["tokens"]),x["stratum"],x["metric"],x["intervention"])==(t,sl,metric,arm))
    old,new = 500_000_000,3_000_000_000
    a = b(old,"overall","leaf_over_root","L7")
    z = b(new,"overall","leaf_over_root","L7")
    first = (f"L7 的叶／根功能代价比从 {float(a['point']):.1%} 降至 {float(z['point']):.1%}，"
             "叶的绝对置零代价和等能量兄弟替换代价均上升，表明根的功能贡献增长更快。")
    two = load("stage2_verified.json")
    if two:
        retain = two["paired_500m"]["overall"]["fraction_locked_advantage_retained"]
        second = f"500M 时 ShuffledLeaf 保留的总体领先比例为 {interval(retain,3)}，归因精度取决于训练中实际层级负载的匹配。"
    else:
        second = "ShuffledLeaf 的共同 EVAL 尚无完整读数，教师映射和确定性冷启动的早期收益仍无法拆分。"
    cut = load("runs/handoff/cutover_gate.json")
    extension = load("handoff_extension_gate.json")
    three_rows = read_csv("handoff_trajectory.csv")
    compare = [x for x in three_rows if x["model"]=="HD4-Handoff-500M" and
               x["metric"]=="delta_vs_locked" and x["stratum"]=="E16_low" and int(x["actual_tokens"])>500e6]
    if compare:
        decide = compare[-1]
        third = f"解绑在最近可与固定 Oracle 配对的 {int(decide['actual_tokens'])/1e9:g}B 低频 SAE NLL 差为 {interval(decide)} nat，根份额及其后续时间轴见下表产物。"
    elif cut and not cut["gate_pass"]:
        third = f"500M 交接即时退化 {cut['delta_nll']:.4f} nat，超过 0.01 nat 阈值，解绑续训未启动。"
    else:
        third = "500M 学生路由解除教师树后能否保住长尾优势仍待实测。"

    slices = ["overall","E16_low","rare_content"]
    names = ["总体","E16 低频","稀有实义词"]
    body = [
        "# HD4-Oracle 因果补测", "", first+"  ", second+"  ", third, "",
        "## 零训练分支干预", "",
        "| L7 总体代价，nat | 500M | 1B | 3B | 500M→3B 变化 |",
        "|---|---:|---:|---:|---:|"
    ]
    for label,arm in [("根置零","root"),("叶置零","leaf"),("等能量兄弟替换","sibling_swap_equal_energy")]:
        rows = [b(t,"overall","delta_nll","L7_"+arm) for t in (old,1_000_000_000,new)]
        change = b(new,"overall","change_500m_to_3b_delta_nll","L7_"+arm)
        body.append("| "+label+" | "+" | ".join(interval(q) for q in [*rows,change])+" |")
    change = b(new,"overall","change_500m_to_3b_leaf_over_root","L7")
    lo = b(old,"E16_low","leaf_over_root","L7")
    lz = b(new,"E16_low","leaf_over_root","L7")
    body += ["",f"总体叶／根代价比的配对变化为 {interval(change)}。低频 SAE 档的比值从 {float(lo['point']):.1%} 降至 {float(lz['point']):.1%}。这识别了各冻结检查点的即时分支功能，能量增长本身对训练轨迹的因果系数仍未知。",""]
    replay = [interval(b(new,s,"delta_nll","all_frozen_500m_route")) for s in slices]
    only_l7 = interval(b(new,"overall","delta_nll","L7_frozen_500m_route"))
    body += [f"在 3B 原权重回放 500M 深四层路径，总体、低频 SAE 和稀有实义词的 NLL 分别增加 {replay[0]}、{replay[1]}、{replay[2]} nat。仅回放 L7 的总体变化为 {only_l7} nat。即使教师投票固定，恢复旧负载偏置产生的路径也没有改善 3B 预测。","",
             "分支消融每次只干预一层，后续层继续用其原生路径。置零和兄弟换叶采用实际 BF16 专家输出，兄弟输出按每位置 L2 范数匹配。95% 区间基于相同 96 序列的 1,000 次配对重抽。[分支 CSV](branch_causal_interventions.csv)","",
             "## 有序训练对照",""]
    for title,root in [("ShuffledLeaf",SHUFFLED),("Handoff",HANDOFF)]:
        progress = training_status(root)
        if progress:
            body.append(f"- {title} 已落盘到 {int(progress['tokens']):,} tokens，第 {progress['step']} 次更新，最近原生训练 NLL {float(progress['loss']):.5f} nat。")
    if not two:
        body.append("- ShuffledLeaf 的 500M 阶段仍待完整的持久化评测证据。未启动解绑续训。")
    else:
        body.append(f"- ShuffledLeaf 在 500M 末段的实际层级负载总变差最大值为 {two['max_500m_realized_load_total_variation']:.3f}。")
        for name,group in zip(names,slices):
            body.append(f"  {name}相对原 Oracle 的 NLL 差为 {interval(two['paired_500m'][group]['shuffled_minus_locked_nll'])} nat。")
    audit = load("shuffle_audit.json")
    if audit:
        leaf = audit["frozen_calibration"][-1]
        body.append(f"- 置换固定分层内标签数量及每叶建图事件质量。迁移了 {audit['build_event_mass_moved']:.1%} 的建图事件质量，零偏置校验面板仍有 {leaf['actual_load_total_variation']:.3f} 的叶负载总变差。训练负载审计用于约束最终的语义归因。")
    if cut:
        body.append(f"- 500M 交接即时 NLL 增量 {cut['delta_nll']:.4f} [{cut['ci_lo']:.4f}, {cut['ci_hi']:.4f}] nat。")
    if extension and "reason" in extension:
        body.append("- 1.5B 的续跑判据缺少同预算的固定 Oracle 留出评测，3B 扩展暂停。")
    body += ["","62.7M 的历史原 Oracle 与 A0 仅有同预算平滑训练记录。250M 的原 A0 仅保留 262M 邻近预算 EVAL，图中用空心点。500M 有匹配预算的双方留出基线。",
             "[短跑 CSV](shuffled_leaf_eval.csv) · [解绑 CSV](handoff_trajectory.csv) · [训练阶段图 1](fig_causal_1_coldstart_vs_semantics.png) · [训练阶段图 2](fig_causal_2_handoff_root_and_nll.png)"]
    p = OUT/"hd4_causal_followup_report.md"
    tmp = p.with_suffix(".tmp")
    tmp.write_text("\n".join(body)+"\n")
    tmp.replace(p)


if __name__=="__main__":
    main()
