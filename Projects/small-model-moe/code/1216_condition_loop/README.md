# 条件复用与 Attention 更新的配对实验

从 [E11 条件使用](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E11_condition_loop/protocol.md)、[E05 求新保旧](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E05_condition_updates/protocol.md)、[E12 组合迁移](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E12_condition_reuse/protocol.md) 或 [日志](../../../../research/small-model-moe/main/explore/1216_condition_loop/log.md) 开始。各实验沿用各自问题和门槛。

## 输入、训练和归档

| 文件 | 用途 |
|---|---|
| common.py、e11data.py、e05data.py、e12data.py | 语言和题表生成、拒绝损坏输入、登记数据与摘要 |
| e11.py、e12.py | R4 循环模型和条件对照。一次只预测末尾一个词。按臂保存整个优化状态 |
| e11_swap.py、e11_paths.py、e11_rounds.py | 冻结模型，跨物品中心差、同表分路、四轮前缀交换。真实第四轮恢复作为检查 |
| e05.py、e05model.py | 两层单头下一词预测。同职业常规练习顺序和第二层 K/O 更新的配对干预。试验轴上的模型梯度独立 |
| launch.sh、job.sh | 由根目录预览并显式提交平台。每次新目录，复制所有依赖，核对哈希和资产 |
| register.py、failures.py、ready.py | 完整回执、失败凭据、开发门槛及独立确认的输入 |
| measure.py、score_loop.py、score_transfer.py、score_swap.py、score_rounds.py | 在登记后的原始读数上逐项复算、按独立世界汇总 |
| score_updates.py、audit_gate.py | 从每题首次连续达标重算等待。复算旧题及默认职业门的影响 |
| paper.py、plots.py、render.cjs、print_art.py | 逐世界数据到 SVG、可编辑标签、矢量 PDF 和 300 dpi PNG |

执行盘为 `/data/250010109/MoE_Router/experiments/1216_condition_loop`。每次计算以该次 `<实验>/<阶段>/release/<版本>/code.sha256` 指向的程序为准。目录中的这些程序可在后续阶段增加复核项。旧任务保持先前快照。重新训练必须按工程流程使用新目录和独立输入标识。以下复算只针对登记完毕的版本。

设 `P=Projects/small-model-moe/code/1216_condition_loop`。`python "$P/score_loop.py" e11 dev r03` 核对原始计数。`python "$P/score_updates.py" dev r01` 根据冻结的共享组资格确定下一阶段主档。`python "$P/audit_gate.py" dev r01` 只在 CPU 读取冻结状态。每个模型的输出在分析前追溯至作业、状态、输入和协议。各真实版本见相应实验的详细记录。

## 两条补充验证

- [E06](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E06_online_updates/protocol.md) 以 `e06data.py` 从过去的词生成标记，`e06model.py` 规定分配与低秩增量，`e06.py` 逐世界训练。`score_online.py dev r01` 复核标记和曝光，固定恒定或衰减步长。确认阶段参数为 `confirm r01`。
- [E13](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E13_first_read/protocol.md) 的 `e13data.py`、`e13.py`、`e13_swap.py` 分别定义输入、单轮限读与冻结换读。`score_binding.py` 在训练后使用阶段名与版本号，在冻结分析后使用 `swap` 和三个实际版本号。`e11_rounds.py` 在有逐轮遮罩时按模型读取，在普通模型上仍沿用完整因果遮罩。
- `check_design.py <实验小写编号> <开发版本> <确认版本>` 比较每份运行快照中真正被训练加载的程序、步长和计数。`check_tables.py <阶段> <版本>` 用每轮尚未达标比例积分的办法复核 E05 的逐题等待。

## 对照、恢复与补充验证

- [E07](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E07_replay_horizon/protocol.md) 使用 `e07data.py` 和 `e07.py` 把相同的 64 轮延长到 256 轮。常规步长固定 0.10，例外步长是它的十三分之一，并在六个预定时点重放三种安排。`score_order.py` 从原始留出预测重建短、长两个期限的等待。
- [E14](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E14_joint_roles/protocol.md) 以 `e14data.py` 与 `e14.py` 回到联合口令任务。`score_roles.py` 核对只有提问端特定位置使用独立权重。`role_path.py` 将 E12 和 E14 的词表差分为末词收到的首轮 K、V 与以后各轮。
- `crossed.py` 与 `score_cross.py` 检查交叉替换。`shared_change.py` 用常规题均值改变低频题单个条件或两个条件。`reword.py`、`position_read.py` 控制语序和首次读取的位置编码。`late_read.py` 沿用原输出层，另查撤掉后续注意力写入和前馈增量的结果。
- `pair_audit.py` 在 E06 的预热、32、64 轮模型上，独立计算一条例外的一次 O 更新改变另一条规则多少。`position_cost.py`、`retention.py` 分别将全词损失定位到具体词位，检查联合学会后又错在哪里。见[协议和追加核验](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E06_online_updates/pair_audit.md)。

## 画图与复核

[会前阅读包](../../../../daily_research_reports/1216/meeting_report/condition_loop/README.md) 不依赖训练目录即可查看。`reading_copy.py` 对每份显示用表登记来源。`examples.py`、`change_examples.py`、`rule_examples.py` 从逐问预测生成可操作案例。`assemble.py` 将全部图和案例嵌在读本里。`present.cjs` 生成投影 PDF。制图复核和离线依赖见[重建说明](../../../../daily_research_reports/1216/meeting_report/condition_loop/source/README.md)。

`ledger.py --complete` 核对每项已完成的训练、重放和失败回执。`register_analysis.py` 记录衍生分析与实际代码快照。`make_bundle.py copy` 只更新展示程序的副本。`make_bundle.py pack` 检查结论和图、读取表哈希、离线重建、ZIP 成员和当日清单。请勿在旧版本上重跑训练或改动已封存的模型文件。

## 两个独立复核

[E08 无标记分配](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E08_prefix_only/protocol.md) 与 [E15 首轮记录](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E15_record_scope/protocol.md) 使用新世界。E08 的 `e08data.py` 保留旧题、前缀、物品边际和出现次数，只改变少数条件下的正确词。`e08model.py` 在同一起点上并列不同学习率和分发规则。`e08.py` 独立存每套预测。E15 的 `e15data.py` 和 `e15.py` 固定训练和换表操作。`e13.py`、`e11_rounds.py`、`crossed.py` 为共同来源。以各次发布包为准。

```bash
python "$P/score_prefix.py" r01
python "$P/coanswer.py" e06 r01
python "$P/coanswer.py" e08 r01
python "$P/rule_examples.py" native confirm r01 "$J/data"
python "$P/rule_examples.py" rotated confirm r01 "$J/data"
python "$P/score_scope.py" r01
python "$P/examples.py" "$J/data" e15 r01 r01
```

`J=daily_research_reports/1216/meeting_report/condition_loop`。上面列的是独立读取已登记证据的入口。固定读数不可覆盖。先做输入、状态与原始读数的严格校验。`coanswer.py` 按职业内的不同目标构造无序题对。同一对先平均相应随机分法，再平均同一世界的题对。不能将相邻轮次或同一题的多个搭档算成独立重复。`report_audit.py` 再由导出的逐题表、每轮曲线和实际首选复核。

## 固定分组与反向写入

[E08 原始机制检查](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E08_prefix_only/detailed.md)在原检查点做复算。`source_match.py` 改一次条件分支写回并重算词表。`prefix_positions.py` 分解两个训练时点、四个句式的损失。`neighbors.py r01` 从三个随机分配和每轮首选重建同题的不同组员。H53 属于事后追查。

[E09](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E09_regular_write/protocol.md) 用 `e09data.py` 从预热前缀做覆盖表，在每一步同组中匹配旧句。`e09model.py` 直接复用 E08 的前向和评估。`e09.py` 逐臂记录全词损失、概率、是否停写和逐句更新长度。`python "$P/score_write.py" r01` 在已完成且登记的运行中重建分配与门控，复核预测，按世界给出结论。序号 0 是独立工程检查，仅调试。

## 读取时间与失准重放

- [E15 首轮限制](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E15_record_scope/detailed.md)。`scope_sensitivity.py` 核对跨批数值。`timing_data.py` 产生独立新表。`timing.py` 使用固定权重。`score_when.py` 在常规题定轮次后计分。`phase_examples.py` 输出可切换的原始答题例子。所有追加分析不改原训练门槛。
- [E09 训练中间](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E09_regular_write/retention_check.md)。`health.py r01` 重算 672 条旧题曲线和中点、终点输出。`e09_audit.py` 为四次故障重放。使用原始数据、原卡数值程序和原权重。在原任务目录之外复原当步，不新选训练配置。`score_step.py r02` 用已登记步前后状态重做 16 组开关和两个缩步。`step_sources.py r02` 单独对每个词求导，检验更新相加与真实一步的误差。保留中止的 r01 预览。r02 为唯一提交的重放。
- `handout.cjs` 排版单页，`handout.py` 输出 A3 矢量 PDF。离线程序以 `step_mix.csv` 等表为输入。不会在读者的电脑上重训。

## 交付与核验

在仓库根目录，令 `P=Projects/small-model-moe/code/1216_condition_loop`，`J=daily_research_reports/1216/meeting_report/condition_loop`。从已登记的原始评估重新汇总后，执行以下检查。读本中的导出数据与实际分析目录逐一比较。

```bash
python "$P/ledger.py" --complete
python "$P/reading_copy.py" "$J"
python "$P/plots.py" "$J"
python "$P/assemble.py" "$J"
python "$P/report_audit.py" "$J" --workspace
```

[离线检查步骤](../../../../daily_research_reports/1216/meeting_report/condition_loop/source/README.md)写明生成印刷图、投影 PDF 与浏览器检查的依赖。归档时 `register_analysis.py` 固定原始与汇总资产对应关系。`make_bundle.py copy` 只复制报告重画代码，`make_bundle.py pack` 验证报告与图，写包后逐项比对哈希。已登记的原始模型、语料和训练日志留在执行盘。
