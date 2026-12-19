# 哪些计算可以复用，哪些注意力更新值得分开

## 先和学长对齐

[单页讲义](brief.pdf) · [一分钟口述](brief.md) · [26 页投影稿](meeting.pdf) · [可离线切换的实测页面](index.html)

会前用单页。会上先讲目的。投影第 6、9 页看条件和轮次。第 11 页比较相同句子的分批。第 20、22、24 页比较分组、共享更新和词位。第 25、26 页核对假设与下一步。

[完整报告](report.md) 有 33 条单句发现。[组会备答](audit.md) 有 63 条复核、原会议出处和 H1 至 H62。编号沿用实验。H59 至 H62 是后续诊断。原假设未通过时保留失败。每个结论紧跟自己的实测图。

| 想核对的问题 | 在本地浏览器打开 |
|---|---|
| 改分部或物品，模型换不换答案 | [原题与交换题](index.html#words) |
| 同一份改动应当哪一轮传给末词 | [常规题先选读取轮次](index.html#phase) |
| 常规操作能不能移到低频组合上 | [改一个条件](index.html#change) |
| 例外何时通过，又在哪一步失去 | [逐题比较学习过程](index.html#rules) |
| 第 46 轮到底是哪一次更新伤害旧知识 | [回放四例，切换梯度来源和参数组](index.html#failure) |

**证据边界**　全部新模型为受控合成英语、单头模型。查表有四轮共享计算，主要监督是末尾一个回答。城镇有两层，每句 14 个预测都参与训练。常规问题和低频问题的含义随任务定义。结论不外推到 1B 语言模型。没有把平均等待折算为吞吐提升。

## 复核与共享

- [逐图文件](figures/) 给出 97 张图各自的可编辑 SVG、矢量 PDF、300 dpi PNG 和作图 CSV。前缀 s 是备答图。图号与报告段落号各自计数。
- [数据](data/) 含独立世界、题目、点值、估计和判断。项目内可按 [来源清单](data/lineage.csv) 对照原始分析。另生成的示例和展示数据由 [独立核验](source/report_audit.py) 对照内嵌结果。
- [复算说明与绘图源文件](source/README.md) · [平台作业清单](data/execution_jobs.csv)。19 个回执含 1 次开发失败。原始语料与模型另按项目登记，未装入本读本。
- 便携副本包含本文件夹与 SHA256SUMS。解压后直接用本地浏览器打开 index.html。图和表内嵌。以下项目目录链接只在科研仓库内有效。

## 项目中的研究记录

[逐时记录](../../../../research/small-model-moe/main/explore/1216_condition_loop/log.md) · [执行凭据](../../../../research/small-model-moe/main/explore/1216_condition_loop/executions.md) · [训练与复现程序](../../../../Projects/small-model-moe/code/1216_condition_loop/README.md)

下表列出原问题、事前协议和结果。确认任务之后追加的检查单列在相应的详细记录中。研究者保留科学裁定权。
<!-- owners -->

| 阶段 | 问题 | 实验 | 记录 |
|---|---|---|---|
| P0、P1 | [08.03 条件单考、联合查表和末轮窄化](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_03_condition_loop_anchor.md) | [E11 方案](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E11_condition_loop/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E11_condition_loop/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E11_condition_loop/detailed.md) |
| P0 | [08.04 物品单考与问题端词的角色](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_04_condition_reuse_anchor.md) | [E12 方案](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E12_condition_reuse/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E12_condition_reuse/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E12_condition_reuse/detailed.md) |
| P0、P1 | [08.05 首轮读取和常规操作转移](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_05_first_read_anchor.md) | [E13 方案](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E13_first_read/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E13_first_read/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E13_first_read/detailed.md) |
| P0 | [08.06 联合任务的提问副本](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_06_joint_roles_anchor.md) | [E14 方案](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E14_joint_roles/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E14_joint_roles/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E14_joint_roles/detailed.md) |
| P0、P1 | [08.07 首轮限读的新世界复核](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_07_record_scope_anchor.md) | [E15 方案](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E15_record_scope/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E15_record_scope/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E15_record_scope/detailed.md) |
| P2、P3 | [12.05 分批与 K、O 的划分](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_05_condition_updates_anchor.md) | [E05 方案](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E05_condition_updates/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E05_condition_updates/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E05_condition_updates/detailed.md) |
| P3 | [12.06 历史条件、停止后保持和例外对](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_06_online_updates_anchor.md) | [E06 方案](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E06_online_updates/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E06_online_updates/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E06_online_updates/detailed.md) |
| P2 | [12.07 同一组句子改顺序，延长训练](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_07_replay_horizon_anchor.md) | [E07 方案](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E07_replay_horizon/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E07_replay_horizon/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E07_replay_horizon/detailed.md) |
| P3 | [12.08 只看前缀，随机分组与同职业分开](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_08_prefix_only_anchor.md) | [E08 方案](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E08_prefix_only/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E08_prefix_only/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E08_prefix_only/detailed.md) |
| P3 | [12.09 在相同组内只改旧句写入](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_09_regular_write_anchor.md) | [E09 方案](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E09_regular_write/protocol.md) | [短版](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E09_regular_write/summary.md) · [复核](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E09_regular_write/detailed.md) |
