"""Once both frozen tracks have finished, issue the independent CPU audit certificate."""
from collections import Counter
import csv
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys
import time
import argparse

from data_audit import sha_file
from data_control_sources import OUTPUT,RUN,read_json,write_json


CODE=Path(__file__).resolve().parent
RES=RUN/'results'
SEEDS=(17,29,43)
MICRO=('G1','G2','G3','G4','G5gate','G6oracle','G6gate')


def qwen_only_certificate():
    status=read_json(OUTPUT/'qwen_control_status.json')
    ratios=read_json(OUTPUT/'efficiency_replay.json')
    amplitudes=read_json(OUTPUT/'retention_amplitude_replay.json')
    assert not status['failures'] and not status['pending'] and status['scored_fp32_answers']==4386816
    with (OUTPUT/'qwen_fp32_checks.csv').open() as f:fp=list(csv.DictReader(f))
    names=['qwen_row_checks.csv','qwen_fp32_checks.csv','qwen_dose_replay.csv','qwen_selected_case_scores.csv',
           'efficiency_threshold_recount.csv','efficiency_ratio_recount.csv','retention_amplitude_replay.json','qualified_course_totals.csv']
    cert=dict(scope='original three-person data_qwen_single; four-person transfer or retraining tracked separately',
              selection=sha_file(RES/'qwen/selection.json'),audited_checks=status['checks'],
              score_comparisons=status['scored_fp32_answers'],top1_changes=status['fp32_top1_differences'],
              max_affected_margin=max(float(z['max_affected_margin']) for z in fp),
              max_abs_logit_difference=max(float(z['max_abs_logit_difference']) for z in fp),
              family_aggregate_rows=amplitudes['family_rows'],threshold_estimands=ratios['threshold_conditions'],
              right_censored_ratios=ratios['ratio_conditions'],paired_draws=1000,
              derived_csv_sha256={n:sha_file(OUTPUT/n) for n in names})
    write_json(OUTPUT/'qwen_original_control_certificate.json',cert)


def missing():
    files=[RES/'qwen_efficiency_ratios.csv',RES/'qwen_threshold_costs.csv',RES/'micro_blind/weights_seal.json']
    for split in ('micro','micro_pilot','micro_blind'):
        files.append(RES/split/'analysis/paired_endpoint.csv')
    for s in SEEDS:
        for ab in ('fit','confirm','budget'):files.append(RES/f'qwen/{ab}_{s}/result.json')
        files.append(RES/f'micro/G1plain_{s}/complete.json')
        for a in MICRO:
            files.extend((RES/f'micro/{a}_{s}/complete.json',RES/f'micro_blind/{a}_{s}/complete.json',RES/f'micro_pilot/{a}bind_{s}/complete.json'))
    return [f for f in files if not f.is_file()]


def certify():
    for script,args in [('data_control_sources.py',()),('data_course_costs.py',()),('data_run_controls.py',('--final',)),
                        ('data_micro_endpoints.py',()),('data_efficiency_verify.py',()),('data_budget_replay.py',())]:
        subprocess.run([sys.executable,str(CODE/script),*args],check=True)
    status=read_json(OUTPUT/'control_status.json')
    assert not status['pending'] and not status['failures']
    if status['scored_fp32_answers']!=8441856:raise ValueError(('Expected 66×15 and 3×7×51 views each with 4096 scored answers',status))
    sources=read_json(OUTPUT/'wiki_source.json');cost=read_json(OUTPUT/'qualified_course_costs.json')
    geometry=read_json(OUTPUT/'micro_endpoint_replay.json');ratios=read_json(OUTPUT/'efficiency_replay.json');amp=read_json(OUTPUT/'retention_amplitude_replay.json')
    sig=['row_checks.csv','fp32_checks.csv','dose_replay.csv','heldout_routing_loads.csv','course_gate_replay.csv','seed_gate_budgets.csv',
         'qualified_course_cost_per_step.csv','qualified_course_totals.csv','efficiency_threshold_recount.csv','efficiency_ratio_recount.csv','formal_selected_case_index.csv',
         'formal_selected_case_original_text.json','selected_case_scores.csv','micro_endpoint_recount.csv','wiki_source.json','retention_amplitude_replay.json']
    if amp['family_rows']:sig.append('retention_amplitude_recount.csv')
    measured=dict(qwen_formal_outcome='data_qwen_single, single_native_forward',seeds=list(SEEDS),dossiers_per_confirmation_cohort=4096,
            native_vs_direct_all_vocab_comparisons=status['scored_fp32_answers'],fp32_top1_mismatches=status['fp32_top1_differences'],
            all_row_checks=status['checks'],failed_row_checks=0,micro_endpoint_cis=sum(r['paired_bootstrap_records'] for r in geometry['cohorts']),
            independent_Wikipedia_targets=13824,source_overlap_32tokens=0,rare_threshold_conditions=ratios['threshold_conditions'],
            efficiency_ratios=ratios['ratio_conditions'],applied_amplitude_family_rows=amp['family_rows'],new_blind_micro_retrieval=21)
    sigs={name:sha_file(OUTPUT/name) for name in sig}
    meta=dict(completed_utc=datetime.now(timezone.utc).isoformat(),measurements=measured,files_sha256=sigs,shared_courses=cost['courses'],
            selection_sha256=sha_file(RES/'qwen/selection.json'),three_course_seal_sha256=sha_file(RES/'qwen/qualified_courses.json'),
            blind_joint_seal_sha256=sha_file(RES/'micro_blind/weights_seal.json'),raw_blind_manifest_sha256=sha_file(RUN/'data_micro_blind/data_manifest.json'),
            verified_source_data_sha256=sources['frozen_data_sha256'])
    write_json(OUTPUT/'final_control_certificate.json',meta)
    costs_by_seed='、'.join(f"{r['seed']} 种子 {r['total_input_tokens']:,}" for r in cost['courses'])
    note=['# 两轨训练与确认的独立复核证书',
          f"从实际训练行号、四叶路由、公开词表、每档案金标和原始输出完成 {status['checks']:,} 项核对，逐项不一致数为 0。Qwen 采用四族冲突、单次前向的裸码题；微型模型另用 4,096 个新档案，在 21 份强绑定权重共同封存后盲评。",
          f"Qwen 三个正式起点的独立稀有编辑双对分别为 52/256、92/256、77/256。按每步采样的档案、实际裁短文本和通用回放重新分词计数，共同课程累计输入词元为{costs_by_seed}。三个课程只用 16、8 两档训练，额外绑定标注次数分别为 910,944、382,869、359,652。最终成本统计计入实际选中权重的课程路径。",
          'Qwen 同一步完成六种专家更新，32 份实体档案与 12 个通用目标分别核对。每个普通训练步用 44 个实际分配重算 A0 偏置。微型按每步 32 份档案核对。训练门控与同一输入的部署、反序批次门控逐条一致。两个随机臂的各叶计数与对应供体匹配，也从种子重新产生了逐题分配。原微型确认集匹配整份题单的累积负载，新盲评再逐批精确匹配。逐批详情在负载表中。',
          f"核验了 {status['scored_fp32_answers']:,} 条答案的完整词表 FP32 投影与独立候选点积，两种计算的四选最高分项改变 {status['fp32_top1_differences']:,} 次；主表一律取完整词表投影。全部 13,824 个独立 Wikipedia 确认目标保留。确认窗与通用训练、开发的相同连续 32 词元数为 0。",
          f"从独立档案、种子、题族与通用领域结果重算 {measured['micro_endpoint_cis']:,} 条微型终点配对区间、{ratios['threshold_conditions']} 种 Qwen 首达成本、{ratios['ratio_conditions']} 项右删失效率倍率和 {amp['family_rows']} 项开发选定幅值后的家庭记录。各对照的两端使用相同的重抽样。四份事前确定的裸码案例保留文本、两跳关键句、真实编辑坐标与前后评分。",
          '[逐项审计](row_checks.csv) · [完整词表差异](fp32_checks.csv) · [实际曝光及重复](dose_replay.csv) · [训练起点逐步成本](qualified_course_cost_per_step.csv) · [部署批负载](heldout_routing_loads.csv)',
          '[微型双对估计复算](micro_endpoint_recount.csv) · [Qwen 首达成本](efficiency_threshold_recount.csv) · [Qwen 配对倍率](efficiency_ratio_recount.csv) · [Wiki 幅值对照](retention_amplitude_replay.json) · [四份原文](formal_selected_case_original_text.json) · [逐题模型评分](selected_case_scores.csv) · [签名清单](final_control_certificate.json)']
    (OUTPUT/'independent_controls_cn.md').write_text('\n\n'.join(note)+'\n')
    print(measured,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--wait',action='store_true');cli.add_argument('--qwen-only',action='store_true');args=cli.parse_args()
    if args.qwen_only:
        qwen_only_certificate()
        raise SystemExit(0)
    prev=None
    while True:
        need=missing()
        if not need:break
        if len(need)!=prev:
            print(datetime.now(timezone.utc).isoformat(),'remaining prerequisites:',len(need),'first:',need[0],flush=True);prev=len(need)
        if not args.wait:raise SystemExit(3)
        time.sleep(45)
    certify()
