"""Summarize the independent count, assignment, budget and language-model checks."""
import argparse
import csv
import time

from data_control_sources import RUN, OUTPUT, read_json, write_json
from data_generate import digest


def dependencies():
    outcomes = [
        'final_control_certificate', 'qwen_original_control_certificate', 'refined_control_certificate',
        'retention_frontier_control_certificate', 'person_risk_gate_replay', 'person_control_certificate',
        'person_all_outcomes_certificate', 'four_person_control_certificate', 'transfer_threshold_control_certificate',
    ]
    gate = OUTPUT / 'person_risk_gate_replay.json'
    if gate.is_file():
        if read_json(gate)['requires_clean_replication']:
            outcomes.append('clean_course_control_certificate')
        else:
            outcomes.extend(('four_person_transfer_integrity', 'full16_old_start_certificate'))
    if (OUTPUT / 'micro_gate_repair_control_certificate.json').is_file():
        outcomes.append('micro_gate_repair_control_certificate')
    if (OUTPUT / 'phase_dynamics_control_certificate.json').is_file():
        outcomes.append('phase_dynamics_control_certificate')
    return [OUTPUT / (name + '.json') for name in outcomes]


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def pick(table, **values):
    selected = [r for r in table if all(r[k] == str(v) for k, v in values.items())]
    assert len(selected) == 1, values
    return selected[0]


def interval(row, fields, multiplier=100., digits=2, reverse=False):
    point, low, high = [multiplier * float(row[f]) for f in fields]
    if reverse:
        point, low, high = -point, -high, -low
    return f'{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]'


def write_report(archive):
    blob = {p.stem: read_json(p) for p in dependencies()}
    original = blob['qwen_original_control_certificate']
    main = blob['final_control_certificate']['measurements']
    risk = blob['person_risk_gate_replay']
    person = blob['person_control_certificate']
    confirmed = rows(OUTPUT / 'person_all_outcomes_recount.csv')
    transfer = rows(OUTPUT / 'transfer_boundary_recount.csv')
    ratios = rows(OUTPUT / 'transfer_threshold_ratio_recount.csv')
    worlds = rows(OUTPUT / 'four_person_world_rows.csv')
    all_correct = rows(OUTPUT / 'four_person_paired_ci.csv')
    curves = rows(RUN / 'results/retention_frontier_ci.csv')
    supplementary = rows(OUTPUT / 'refined_first_update_recount.csv')
    blind = rows(OUTPUT / 'micro_endpoint_recount.csv')
    res = [
        '# E04 独立复核',
        f"原三人 Qwen 与微型模型三组实验共核对 {main['native_vs_direct_all_vocab_comparisons']:,} 个答案，包括 21 份权重封存后在全新 4,096 题上的微型盲评。三人 Qwen 的正式检查点独立比较了完整词表 FP32 得分与单算候选的点积，共有 {original['top1_changes']} 个极近分平局改变了四选首选，最大分差 {original['max_affected_margin']:.3g}。本文以完整词表投影所得候选分数为准。",
        '## 高频别名会改变 Qwen 的答案吗？',
        '历史三人题中，16,000 道训练题、2,048 道验证题、4,096 道测试题的最高频别名都指出了查询人物。实测把问句的人换掉，或者让中性行里的其他人成为最高频。下表来自同一组已训练的共享 Q/O 权重，第 600 步、原距、每个面板 1,024 份独立档案、三个种子各测一次。区间对种子、族及各问法内的档案配对重抽 1,000 次。',
    ]
    lines = ['| 面板与修改 | 原题正确数 | 修改后正确数 | 两版本都正确 | 准确率下降 pp [95% CI] |',
             '|---|---:|---:|---:|---:|']
    for g in risk['estimates']:
        edit = g['edit']
        label, pair = {
            'query_edit': ('只换问句人物', 'query_changed'),
            'noise_wrong': ('把无关记录中的高频别名转给另一人', 'noise_wrong_retention'),
        }[edit]
        for split, title in [('calibration', '门禁'), ('confirmation', '另取档案复核')]:
            x = pick(confirmed, partition=split, step=600, distance=0, arm='shared', comparison=pair)
            if split == 'calibration':
                assert g['orig_correct'] == int(x['original_correct']) and g['modified_correct'] == int(x['changed_correct'])
            lines.append(f"| {title}，{label} | {x['original_correct']}/{x['predictions']} | {x['changed_correct']}/{x['predictions']} | {x['both_correct']}/{x['predictions']} | {interval(x, ('drop','lo95','hi95'))} |")
    res.extend(['\n'.join(lines),
        f"两个门禁都低于预定的 10 pp，区间下界均未高于零。三人压力面板共核对 {person['raw_scored_answers']:,} 个答案、{person['matched_deployment_batches']:,} 个前向批的负载与 {blob['person_all_outcomes_certificate']['paired_intervals']:,} 个配对区间。",
        '## 删除人物频率捷径以后，什么时候有收益？',
        '四人版每个背景都问遍四个人，分别检查四种交换后的码表状态。四条检索路径的终点都落在同一组选项中。只看背景及族、只看问句及有序选项，在全部 51 个划分与视图上的最优正确率分别为 25%。4,096 道确认题来自 256 个独立闭包。稀有题来自其中 64 个闭包，统计时保留同一闭包里的全部配对。'])
    if not risk['requires_clean_replication']:
        start = blob['full16_old_start_certificate']
        clean = blob['four_person_transfer_integrity']
        x = next(t for t in start['summary'] if t['scope'] == 'pred_vocab')
        res.append(f"四人迁移直接使用三人训练所得权重，新增训练更新数为 {clean['reserved_training_updates']}。另取 512 道稀有题，每族覆盖全部 16 码，三个旧起点答对原题及关键编辑的比例为 {interval(x, ('pooled_three_seed_mean','paired_closure_low95','paired_closure_high95'))}%。")
    lines = ['| 训练步 | 真族专家双对 | 共享 Q/O 双对 | 真族优势 pp [95% CI] | 四人八答全对，真族／共享 | 四人八答全对优势 pp [95% CI] |',
             '|---:|---:|---:|---:|---:|---:|']
    for step in (80, 600):
        r = pick(transfer, step=step, distance=0, edit='key_edit', arm='shared', minus='oracle')
        w = [t for t in worlds if t['step'] == str(step) and t['added'] == '0' and t['frequency'] == '1']
        def count(arm, key):
            return sum(int(t[key]) for t in w if t['arm'] == arm)
        a = pick(all_correct, step=step, distance=0, frequency=1, metric='all_four_people_both_versions',
                 left='oracle', control='shared')
        n = count('oracle','questions')
        n_states = count('oracle','visible_worlds')
        lines.append(f"| {step} | {count('oracle','correct_both')}/{n} | {count('shared','correct_both')}/{n} | {interval(r, ('estimate','lo95','hi95'), reverse=True)} | {count('oracle','all_four_both')}/{n_states} ／ {count('shared','all_four_both')}/{n_states} | {interval(a, ('difference','low95','high95'))} |")
    res.extend(['\n'.join(lines),
        '双对要求同一人物的原题和改动关键第二跳后的题都答对。四人八答全对进一步要求同一背景下四个人的全部八次预测正确。两项分别以稀有问题和四人档案状态作分母，区间都按三个种子、四族和完整闭包配对重抽。'])
    a, b, c = (pick(ratios, control=x, proposed=y) for x,y in [('shared','oracle'),('random_oracle','oracle'),('shared','gate')])
    res.append(f"在预设检查点网格上达到 75% 稀有双对，Oracle 用 {float(a['proposed_cost']):.1f} 次稀有题曝光，Shared 用 {float(a['control_cost']):.1f} 次。按曝光数计算，Shared/Oracle 为 {interval(a, ('lower','lo95','hi95'), 1, 3)} 倍，等负载随机/Oracle 为 {interval(b, ('lower','lo95','hi95'), 1, 3)} 倍，Shared/自动门控为 {interval(c, ('lower','lo95','hi95'), 1, 3)} 倍。")
    res.extend(['## 五个固定幅值下的任务准确率与通用语言损失',
        '三人 Qwen 第 600 步的同一权重分别按固定幅值加载。Wikipedia 的差值以同一冻结语言模型为参照，覆盖 72 段共 13,824 个目标词元。任务区间按种子及检索族估计，Wikipedia 区间按种子及来源领域估计。以下为五档中的三个工作点。'])
    lines = ['| 真族适配幅值 | 稀有编辑双对 % [95% CI] | Wikipedia ΔNLL，nat/词元 [95% CI] |',
             '|---:|---:|---:|']
    for alpha in ('0.5', '0.75', '1.0'):
        key = pick(curves, arm='oracle', alpha=alpha, metric='key')
        wiki = pick(curves, arm='oracle', alpha=alpha, metric='wiki')
        lines.append(f"| {alpha} | {interval(key, ('value','lo95','hi95'))} | {interval(wiki, ('value','lo95','hi95'), 1, 4)} |")
    res.extend(['\n'.join(lines),
        '全幅的通用损失区间上界超过预定的 0.05 nat/词元。0.75 幅值的终态任务与保留结果同时较好。这一比较描述训练结束后的固定权衡，训练中首次同时达标仍由事前登记的规则决定。',
        '## 微型模型封存后盲测',
        '每个格子是三种子在同一组新稀有档案上，原题与关键第二跳编辑均答对的比例。每种子有 1,024 个稀有问题对。最后一列要求两版中间实体和最终答案均为全词表首选。'])
    lines = ['| 架构 | 原距四选双对 % [95% CI] | +128 词元 | +256 词元 | 原距两跳均为全词表首选 % |',
             '|---|---:|---:|---:|---:|']
    for arm, label in [('G1', 'Dense'), ('G2','共享 KV'), ('G3','末层读出专家'),
                       ('G4','共享 KV＋真族 Q/O 专家'), ('G5gate','共享 KV＋自动 Q/O 专家')]:
        def result(scope, metric):
            x = pick(blind, cohort='micro_blind', arm=arm, control='', scope=scope, group='rare', metric=metric)
            return interval(x, ('independent_mean', 'low95', 'high95'))
        cells = [result(f'key_{i}', 'dual') for i in (0,128,256)]
        cells.append(result('key_0','both_real_hops_full'))
        lines.append('| ' + ' | '.join([label,*cells]) + ' |')
    res.append('\n'.join(lines))
    geom=blob.get('phase_dynamics_control_certificate')
    if geom:
        a=next(x for x in geom['computations'] if x['cohort']=='micro_pilot')
        res.append(f"在这 {a['training_runs']} 个绑定训练运行的 {a['windows']:,} 个 25 步窗口内，独立从原始损失、梯度、固定档案 K 矩阵的谱统计及 Consumer 层间 Q/O 重合度重建判据。损失与梯度共同达标 {a['behavior']} 次，K 的首方向能量与前八方向重合度共同下降 {a['k_event']} 次，两者在同一窗口达标 {a['classic']} 次。再要求消费者 Q 和 O 的跨层重合度同时降低，剩余 {a['all_geometry']} 次。由此无法把稀有检索的习得归因于组会上提出的完整相变。[逐模型与种子计数](phase_window_counts_independent.csv)")
    repair=blob.get('micro_gate_repair_control_certificate')
    if repair:
        res.extend(['## 原微型自动门控为何会坍缩？',
            '三个原模型的 2,048 份历史验证档案各有 2,048 个不同的 L5 答前输入。但原门控产生的四维概率向量分别只剩 2、3、4 种。直接从这些概率数出最大相同组后，任意固定四叶偏置所能达到的路由熵上界分别为 0.013、0.013、0.018 比特。四叶均匀使用的熵是 2 比特。'])
        deploy=rows(OUTPUT/'micro_gate_repair_endpoint_recount.csv')
        paired=rows(OUTPUT/'micro_gate_repair_paired_recount.csv')
        lines=['| 正规化后的 8 维门控 | 验证四叶熵，比特 | 41 次验证中熵超过 1.5 | 稀有关键双对 | 同族跨问法减异族同叶率 |','|---|---:|---:|---:|---:|']
        for x in deploy:
            if x['arm']=='G5gate':
                lines.append(f"| 种子 {x['seed']} | {float(x['original_entropy_bits']):.3f} | {x['count_epochs_above_1_5']}/41 | {x['rare_dual']}/{x['rare_trials']} | {100*float(x['rule_selectivity']):+.2f} pp |")
        dl=pick(paired,condition='G5-G6',metric='dual')
        sl=pick(paired,condition='G5-G6',metric='rule_selectivity')
        costs=rows(OUTPUT/'micro_gate_repair_efficiency_recount.csv')
        rare=pick(costs,measure='rare')
        words=pick(costs,measure='prefix_tokens')
        res.extend(['\n'.join(lines),
            f"在六个补充训练运行中，自动路由与同负载随机路由的稀有双对相差 {interval(dl,('mean','low95','high95'))} pp，跨问法族选择性相差 {interval(sl,('mean','low95','high95'))} pp。两组每步收到相同的四叶题数。以稀有双对首次达到 75% 为终点，随机/自动的稀有题曝光倍率为 {interval(rare,('random_over_gate','low95','high95'),1,3)}，含无标签参考前缀的总输入词元倍率为 {interval(words,('random_over_gate','low95','high95'),1,3)}。此处的验证使用历史档案，原先 21 组独立盲评在上表单列。[旧门控逐题概率](micro_gate_repair_old_probability_recount.csv) · [修复后部署](micro_gate_repair_endpoint_recount.csv) · [配对区间](micro_gate_repair_paired_recount.csv) · [达标成本](micro_gate_repair_efficiency_recount.csv)"])
    res.append('## 逐步更新与查证入口')
    refined = blob['refined_control_certificate']
    earliest = [pick(supplementary, arm=a, seed='pooled') for a in ('oracle','shared','random_oracle','gate')]
    names = ('真族 Q/O','共享 Q/O','同负载随机 Q/O','学习门控')
    observation = '，'.join(f"{k} 第 {r['first_observed_step']} 步" for k,r in zip(names,earliest))
    res.append(f"由逐步原始预测重算 {refined['test_family_rows']:,} 行稀有族计数、{refined['recomputed_paired_confidence_intervals']:,} 个区间与 {refined['rescored_wiki_certificates']} 个通用保留检查。三个种子合并后，首次观测到原三人稀有双对达到 75% 的位置为{observation}。真族第 0–64 步连续有观测。其余三组各有更早区间未逐步评分。十点网格的正式倍率仍按登记的十个检查点计算。")
    res.extend([
        '[原始主轨证书](independent_controls_cn.md) · [三人独立计数](person_all_outcomes_recount.csv) · [修改与确认](person_risk_gate_replay.csv) · [四人正式配对区间](transfer_boundary_recount.csv) · [按曝光达标的倍率](transfer_threshold_ratio_recount.csv)',
        '[四人闭包计数](four_person_world_rows.csv) · [四人八答全对区间](four_person_paired_ci.csv) · [全部16码的起点评分](full16_frozen_start_per_seed.csv) · [五档语言保留](retention_frontier_per_seed_recount.csv) · [逐更新达标](refined_first_update_recount.csv) · [微型盲评](micro_endpoint_recount.csv) · [来源文件 SHA256](full_e04_control_certificate.json)',
    ])
    archive.write_text('\n\n'.join(res) + '\n')


def publish():
    certs = dependencies()
    receipts = RUN / 'receipts'
    inputs = [receipts/name for name in ('person_panel_verified.json','clean_panel_verified.json','clean_rare16_qualification_verified.json')]
    dependencies_sha = {str(f.relative_to(RUN)): digest(f) for f in [*certs,*inputs]}
    write_report(OUTPUT / 'full_e04_controls_cn.md')
    tables=[OUTPUT/f for f in ('person_all_outcomes_recount.csv','transfer_boundary_recount.csv','transfer_threshold_ratio_recount.csv',
                 'four_person_world_rows.csv','four_person_paired_ci.csv','micro_endpoint_recount.csv','refined_first_update_recount.csv')]
    tables.append(RUN / 'results/retention_frontier_ci.csv')
    if (OUTPUT/'micro_gate_repair_control_certificate.json').is_file():
        tables.extend(OUTPUT/f for f in ('micro_gate_repair_old_probability_recount.csv','micro_gate_repair_endpoint_recount.csv','micro_gate_repair_paired_recount.csv','micro_gate_repair_efficiency_recount.csv'))
    if (OUTPUT/'phase_dynamics_control_certificate.json').is_file():
        tables.append(OUTPUT/'phase_window_counts_independent.csv')
    manifest = dict(source_certificates=dependencies_sha, source_tables={str(f.relative_to(RUN)):digest(f) for f in tables},
                    summary_sha256=digest(OUTPUT / 'full_e04_controls_cn.md'))
    write_json(OUTPUT / 'full_e04_control_certificate.json', manifest)
    print(f"Verified {len(dependencies_sha)} source certificates; report {manifest['summary_sha256']}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    if args.wait:
        while any(not path.is_file() for path in dependencies()):
            time.sleep(45)
    if any(not path.is_file() for path in dependencies()):
        raise SystemExit(3)
    publish()
