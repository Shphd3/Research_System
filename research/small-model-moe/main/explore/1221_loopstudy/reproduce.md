# L8 重读验证与复查入口

[从结果回到待证问题](log.md) · [H14](../../problem_anchors/10_loop_mechanisms/H14_relation_loop/anchor_cn.md) · [阅读页](../../../../../daily_research_reports/1221/loopstudy/index.html) · [全部脚本](../../../../../Projects/small-model-moe/code/1221_loopstudy/)

## 先核查结论

| 需要复查的主张 | 最短路线 |
|---|---|
| 换问句对 Q7 和 Q8 的影响 | [查询对照表](carry_detail.csv) 取 case 为 base-15259、subset 为 all、measure 为 I。old 是用 Q7，both 是用 Q8。取 Q8-Q7，再按 jobs_minus_things 读组间差。分组明细在 [原组表](carry_by_group.csv) |
| 完整查询和混合增量的区别 | [测前定义](s10.md)、[干预](../../../../../Projects/small-model-moe/code/1221_loopstudy/carry.py)、[全路径](carry_effects.csv)。o 换对象，s 换称谓。这里 NLL 用 s−o，负值表示异题更差。[分层表](carry_detail.csv) 中 loss_increase 反过来用 o−s，损伤为正。A−B 的 loss_increase 列是 B 的损失减 A 的损失 |
| 选择性与真实概率 | [新词表](generalization.csv)、[分解及题内差](specificity.csv)、[真实文本反例](counterexamples.csv)，id 1966 与 1967。列 label 后的序号对应 vocab.json 中 concepts 顺序，每类两个词，值是全词表 log p |
| 真实可省哪部分 | [代表点](confirm_effects.csv) 按 extra 和 base-15259 筛选，与 [风险](confirm_risks.csv) 合看。短文共 32 个等权批次。原始 confirm_extra_base-15259.npz 中 A 是完整逐词损失，其他动作已扣除 A。S3 raw 文件保留绝对损失 |
| 分布变化及同幅度对照 | [匹配文档](matched_documents.csv)、[两路尺度](branch_scales.csv)、[目标与 KL](matched_effects.csv)。前缀 kl_ 表示 KL(完整模型‖干预模型)，mF 和 m0 是各自方向缩至共同范数。src8 只刷新晚期源，因此移除的是直读取新值的增量。raw8 反之 |
| 部署开销 | [先定口径](timing.md)、[硬件](hardware.json)、[核验](kernel_checks.csv)、[时间](timings.csv)。series 为 selected、stage 为 attn，取 batch 和 length 对应中位数。只比较 L8 的一步，不含专家、全网和训练 |

注意同一字母的使用范围。S1/S2 和 S5 的 F 指复用读出且移除专家。在结构策略与 S7、S8 中，F 指选定的六个查询头只更新晚期源。V 指另外搜索出的六个头只更新直读。sameV 固定 F 的六个头只更新直读。八头更新晚期源在结构表记为 src8，新词表记为 source。E 跳过本轮更新，保留来源槽，L9 正常重算。E 没有模拟重新训练。

全部正式汇总表在这里。执行盘根目录另有运行期间的临时汇总，不用它们替代本目录的完成版。完整原始数组、线索原文、代码快照、输入清单和 SHA256 清单均在 [本地执行目录](/data/250010109/MoE_Router/experiments/1221_loopstudy/)。[证据索引](/data/250010109/MoE_Router/experiments/1221_loopstudy/archive/INDEX.md) · [摘要](/data/250010109/MoE_Router/experiments/1221_loopstudy/SHA256SUMS) · [本地核对回执](../../../../../.research/runtime/1221_loopstudy/checks.log)

## 不启动模型的复算

从 Research_System 根目录执行。第一段只读原有文件，包括直接用 1,536 对问句重算跨组差值。第二段把查询、等幅和反证表重建到新建临时目录。不会改训练或原始证据。

~~~bash
source Projects/small-model-moe/code/1221_loopstudy/env.sh
source "$U/cases.sh"
(cd "$O" && sha256sum -c SHA256SUMS --quiet)
python "$U/verify.py" "$O" "$L"
temp_result=$(mktemp -d)
cp "$L/structure.json" "$temp_result/"
python "$U/match_stats.py" "$O" "$temp_result"
python "$U/carry_stats.py" "$O" "$temp_result"
python "$U/carry_detail.py" "$O" "$temp_result"
python "$U/detail.py" "$O" "$temp_result"
for name in matched_effects branch_scales head_proxy carry_effects carry_checks carry_by_group carry_detail specificity counterexamples
do
    cmp "$temp_result/$name.csv" "$L/$name.csv"
done
~~~

## 从头重放时的顺序

下列是计算依赖清单。执行前已有的原文、确认集和时点由各 S 文件记录。它们不是新的训练指令。若重做，O 必须是同一 experiments 父目录中新建的空目录，L、Z、D 分别用空目录代替，保留原始环境和输入。L 在这里临时表示新汇总目录。脚本按本地执行盘的来源名找历史权重及语料，输入校验由 access 和 more_assets 使用独立 catalog。模型每次载入均核对结构、种子、步数和训练数据摘要。V7 另核源码摘要，最后用原生前向重放检查误差。取同样终点的冻结快照，未写入训练进程。

~~~bash
source Projects/small-model-moe/code/1221_loopstudy/env.sh
source "$U/cases.sh"
O=$(mktemp -d "$(dirname "$O")/loop_replay_XXXXXXXX")
L=$(mktemp -d)
Z=$(mktemp -d)
D=$(mktemp -d)
early="base-6000 full-6000"
five="base-15259 nomix-15259 unet2-15259 full-15259 latest-15259"
terms="base-15259 nomix-15259 unet2-15259 full-15259 base-6000"
python "$U/access.py" "$Z"
python "$U/more_assets.py" "$Z" 15259
python "$U/facts.py" "$O"
python "$U/fact_run.py" "$O" $ALL
python "$U/fact_stats.py" "$O" "$L"
python "$U/innovation.py" "$O" $ALL
python "$U/innovation_stats.py" "$O" "$L"
python "$U/news_data.py" "$O" "$L" "$Z"
python "$U/natural.py" "$O" fit,dev $early
python "$U/policy.py" "$O" "$L"
python "$U/natural.py" "$O" test,long $ALL
python "$U/evaluate.py" "$O" "$L"
python "$U/structure.py" "$O" "$L" fit,dev $early
python "$U/structure.py" "$O" "$L" test,long $ALL
python "$U/questions.py" "$O"
python "$U/ask_run.py" "$O" $ALL
python "$U/ask_stats.py" "$O" "$L"
python "$U/question_cross.py" "$O"
python "$U/question_cross.py" "$O" $MAIN
python "$U/cross_stats.py" "$O" "$L" $MAIN
python "$U/confirm_data.py" "$O" "$L" "$Z"
python "$U/confirm.py" "$O" "$L" $MAIN
python "$U/plan_stats.py" "$O" "$L" $MAIN
python "$U/task_budget.py" "$O" "$L" $MAIN
python "$U/vocab.py" "$O"
python "$U/vocab_run.py" "$O" "$L" $terms
python "$U/task_stats.py" "$O" "$L" $MAIN
python "$U/detail.py" "$O" "$L"
python "$U/speed.py" "$O" "$L"
python "$U/match_length.py" "$O" "$L"
python "$U/match_length.py" "$O" "$L" $five
python "$U/match_stats.py" "$O" "$L"
python "$U/carry.py" "$O"
python "$U/carry_stats.py" "$O" "$L"
python "$U/carry_detail.py" "$O" "$L"
python "$U/verify.py" "$O" "$L"
python "$U/figures.py" "$L" "$D"
python "$U/report.py" "$O" "$L" "$D"
~~~

## 运行边界

- [初次资产检查](../../../../../.research/runtime/1221_loopstudy/access.log)与[复核](../../../../../.research/runtime/1221_loopstudy/access2.log)包括早期输入和 V6 第 30,518 步。[第 15,259 步](../../../../../.research/runtime/1221_loopstudy/access_15259.log)单列。权重原处持有。报告指向执行盘归档及协作仓，未提交、发布或同步到外部。
- 训练日志的时点[恢复时](../../../../../.research/runtime/1221_loopstudy/later_train.log)和[复核时](../../../../../.research/runtime/1221_loopstudy/end_train.log)只说明原训练仍在前进。用于机制的权重步数以表中 case 为准。
- 部分失败与修正见[原日志](log.md)。S9 两次修正前的代码、错误分数与控制台记录不覆盖。生成阅读页的第一次浏览器检验识别了分组键缺失，改正后重新检查了有脚本、无脚本、窄屏及每个交互组合。[页面检查](../../../../../.research/runtime/1221_loopstudy/render.log) · [交互检查](../../../../../.research/runtime/1221_loopstudy/ui.log)
