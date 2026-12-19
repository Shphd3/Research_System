# 12 月 16 日　公共条件、Loop 与学习更新

[08.03](../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_03_condition_loop_anchor.md) · [12.05](../../problem_anchors/12_attention_update_allocation/subanchors/12_05_condition_updates_anchor.md) · [E11](../../experiments/08_common_tail_attention_overlap/E11_condition_loop/protocol.md) · [E05](../../experiments/12_attention_update_allocation/E05_condition_updates/protocol.md)

## 00:47–00:52 上海时间　重新对齐目的

研究者明确接受 P0–P3，授权自行形成协议、执行实验、批判性复核和组会交付。继续用本方法线指定的四卡 5090 Reserved。由本对话 01a2700c-00d2-7ca0-be2c-3f34f6354f14 监测。新实验不占用 E10、E03、E04 未打开的确认世界。科学接受仍由研究者决定。

- [会前对接 13:02–16:53](/root/.codex/attachments/f15074d1-9444-44ac-ae47-5e93be27be3e/1215-会前对接-1.md#L135) 黄睿钧提出根据 Common 区分长尾，验证改变计算是否影响模型，同时看 Loop 分阶段变化。邓星宇确认沿两线继续。未指定具体算法。
- [主讨论 15:39–17:21、18:23、21:39–23:34](/root/.codex/attachments/f15074d1-9444-44ac-ae47-5e93be27be3e/1214-小模型训练10-主讨论-勘误转写稿.md) 尚老师提出匹配与传递、组合已有知识和逐轮积累的直觉。匹配依赖少量维度与跨轮确实使用分部信息是不同命题。
- [目的重述](/root/.codex/attachments/5964111b-54f2-4360-ba1c-114048c22351/1214-小模型训练10-目的重述-勘误转写稿.md)和 [Intuition](/root/.codex/attachments/f15074d1-9444-44ac-ae47-5e93be27be3e/1214-小模型训练10-Intuition-勘误转写稿.md)提醒按当前预测任务定义语义。[建模稿](/root/.codex/attachments/ff910e71-0d15-4c68-8ea9-37149e65314d/1215-公共与长尾知识的层级建模.md)作为动机。用交叉条件，不假定知识有唯一父节点。

**AI 事先审核。** 前一轮常规题失败，低频差不能解释为长尾机制。二口令简化会改变难度，补四口令单字段。替换可能携带答案，分开同表和跨表。常规撤掉会使适用范围失去监督，改用相同数据。对定向拆分另设强共享、随机门、随机方向和缩步对照。每条判据以对应冻结版为准。

复用 E10 的表生成和同一单头循环模型，E03 的词表、句子银行、预热与配对训练顺序。修改干预和联合评分。旧确认集、协作仓、旧检查点不作自选重复。未使用外部语料或跨任务模型迁移。

## 00:57　E11 开发运行前

[冻结协议](../../experiments/08_common_tail_attention_overlap/E11_condition_loop/protocol.md)及[哈希清单](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e11-freeze.sha256)。已复用 E10 输入构造及模型和 E03 事件写入。数据检查 [data_cl_e11_dev_20261216_v1](../../../../../assets/checks/2026-12-16_cl_e11_dev_input.json)。最初表格断言误把两种措辞也要求逐字相同，改为检查同一批三元组，同时严格要求每对题只换一词。八臂 CPU 第四步恢复复现第八步。故意损坏检查改用非口令的合法无符号整数 0，避免 NumPy 溢出。r01 只截取了预览的前段，未提交。r02 使用同一程序和完整预览。预期与分支见 `3、`15。四卡独立任务，工程检查未通过不得跑开发。

## 01:02　E05 预检

[运行前协议](../../experiments/12_attention_update_allocation/E05_condition_updates/protocol.md) · [冻结清单](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e05-freeze.sha256) · [开发输入核验](../../../../../assets/checks/2026-12-16_cl_e05_dev_input.json)。使用 2026122600 工程，2601–2604 开发。P2 每题每轮恰好三句同职业。已验证 First、Last、Spread 逐轮训练句多重集合一致。P3 每轮恰好 42 条例外，各一次。预期 H4 看顺序，H5 与 H6 看 O-X 与 K-H。候选击败等步长 Dense 只是第一步，若缩步或随机对照能解释则不认定独特机制。工程先演练异常拒绝、零增量等价、同门与互补更新系数、计数及恢复。

## 01:05–01:14　E11 开发与故障定位

[任务 pt-f61lwvz6](/data/250010109/MoE_Router/experiments/1216_condition_loop/e11/dev/release/r02/status.json) 从 01:05:54 在四张 5090 启动。工程八臂恢复通过。四世界 J 的常规题在 1,024 步接近四选一，延长并重启调度后有三个常规正确 ≥70%。不能把前后差归因于纯时长，也不能跳过独立确认。

[故障记录](/data/250010109/MoE_Router/experiments/1216_condition_loop/e11/dev/r02/dev-0.log) 在 I4 的评估断言中止了三个进程。此臂四条分部相同。将第四轮的两组比较错误应用到了单字段，会选出空组，掩码全空时首行仍可能被误判为选中。修复只在两分部各两条、四个不同口令时计算 G/F，保留对应断言。只有口令唯一时才报告行命中。P0 全词表预测、优化、全部种子、时点和 P1 的题均不变。增加[两面板八臂工程复核](/data/250010109/MoE_Router/experiments/1216_condition_loop/local-engineering/sm1b/log)。重新用 r03 跑全部开发，用两次都完成的模型对照初值、终值、逐步训练及逐题读数。保留失败，不将重复计入样本量。冻结文档中游离的反引号后接数字时表示章节，例如 E11 第 9 节指向第 15 节，实际以原有数值条件为准。

## 01:15–01:18　E11 r03，P1 补充检验

[故障证据](/data/250010109/MoE_Router/experiments/1216_condition_loop/e11/dev/release/r02/certificate.json) · [90 个工程与残存状态](../../../../../assets/checks/2026-12-16_cl_e11_dev_r02_partial.json)。平台已记 FAILED。r03 在 01:15:37 获得任务 [pt-vmjdoxm5](/data/250010109/MoE_Router/experiments/1216_condition_loop/e11/dev/release/r03/status.json)。四卡独占本线，无重复在跑。数据、评估和训练时点与主协议一致。

回看会前对接 13:36、14:06，决定把“改模型能不能变”和“Loop 哪一轮变”连起来。[补充检验](../../experiments/08_common_tail_attention_overlap/E11_condition_loop/paired_paths.md) · [冻结哈希](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e11-paths.sha256)。开发部分正确率已知。使用同一表配对的两种问题，只换末位与只换前缀互为反向处理。只换 Q4 时看答案，记录排名复制是代数恒等式。若只改排名不改答案，则不将这种干预作为方法依据。工程用未训练模型验证差值加回和第四轮手工回放，最大绝对误差均为 1.79e−7，不作机制证据。

## 01:23–01:25　P0 与 P1 的训练对照

r03 已在四卡运行。四世界 1,024 步的 J 常规读数与前次一致。上次部分开发里 B 用别名得 100%，BD 直写分部名约 50%。I 的物品切换双对不到 2%。这提示“看起来简单”等价于“在该训练目标上更易学”未经证明。又核对导师 18:23 组合例子和建模稿 2.1，判断是否真正需要目标交叉格本身的监督会影响下一步取舍。

[08.04](../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_04_condition_reuse_anchor.md) · [E12 冻结](../../experiments/08_common_tail_attention_overlap/E12_condition_reuse/protocol.md) · [哈希](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e12-freeze.sha256)。H7 固定目标题比较其他练习，H8 取消整个目标组合。H9 和 H10 检查物品单条件题的角色耦合，不能解释成分部别名实验的直接因果鉴别。若没有目标格也能做题，优先把可复用的检索与要记的新事实分开研究。若同词的独立更新没有帮助，不能从别名差距直接推断应该拆词表或 K。E12 作为 P0/P1 补充在主线独立确认和冻结干预后运行。

## 01:31–01:33　E05 前置复核

E11 复跑的四个 J 均与前次更新日志逐字节一致，最终参数摘要一致。I4 已完成首个全量和末个全量面板。物品四候选四个世界出现三个低、一个满分。后续复核将呈现每个世界，不删失败模型。

E05 启动前重查 E03 默认关系被移除的混杂。H4 在每轮同样的 39 条中只调整同职业三句的位置。若差别只在即时概率出现，就不能称更早联合稳定。H5/H6 共享强对照与分配用同样监督。若同维随机或缩步也改善，就保留工程差异，否定所提方向的唯一性。[工程证明](/data/250010109/MoE_Router/experiments/1216_condition_loop/local-engineering/sm05a/smoke/2026122600/P3/proof.json) 已验证相同起点、前缀可见、互补门的直接传递为 0、相同门传全步、投影幂等和恢复。[所有 CPU 工程状态登记](../../../../../assets/checks/2026-12-16_cl_local_trials.json)。均不纳入实际科学对比。

## 01:33–01:35　P0 开发结束，P1 分轮推断事前登记

[E11 r03 平台与日志](/data/250010109/MoE_Router/experiments/1216_condition_loop/e11/dev/release/r03/certificate.json) 成功，四卡，4 世界 × 8 臂。每模型 524,288 答案，96 个正式检查点和 16 个工程状态。[严格检查](../../../../../assets/checks/2026-12-16_cl_e11_dev_r03.json) · [前次完成的 23 条精确复核](/data/250010109/MoE_Router/experiments/1216_condition_loop/e11/dev/release/r03/previous.csv)。初值、终值、实际输入、每步损失、两时点预测和 QK 分数均逐项相同。r02 全部剔出独立计数。

[逐题重算](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e11_dev_r03/raw.csv) · [确认条件](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e11-confirm-gate.json)。J 在 81731、81732、81734 达标，81733 未达标。保留四个，按原方案以五臂进入 81801–81812 独立确认。I4 只有 1/4 过线，B4 有 3/4。不能说两条件独立学会而组合失败。已登记[独立输入](../../../../../assets/checks/2026-12-16_cl_e11_confirm_input.json)。P2、P3 开发已在 01:33:21 提交 [pt-1vql2mw1](/data/250010109/MoE_Router/experiments/1216_condition_loop/e05/dev/release/r01/status.json)，保持串行使用四卡。

三个会答的 J 在低频第二轮四口令行命中为 81.2%、86.4%、81.2%，第四轮为 58.4%、64.9%、62.7%。这种开发观察不代表模型已把答案搬入末位。回看主讨论 21:39–23:34 后，加入对条件和内容分别做干预的 [P1 分轮对照](../../experiments/08_common_tail_attention_overlap/E11_condition_loop/round_transfer.md)。同一冻结前缀只改变每轮最后一词可以读到什么。若交换第二轮内容即可改答案，比行命中更支持该通路。若只改分数不改答案，停止按分数确定阶段。主协议不变。

## 01:36–01:40　两项审计

分轮计算的技术预检只用开发模型前 64 问。[输入复验](../../../../../assets/checks/2026-12-16_cl_paths_dev_preflight.json)。把注意力拆开求和时，81734 的第一轮替换误差 0.00019455，大于 0.0001。[保留旧版](/data/250010109/MoE_Router/experiments/1216_condition_loop/local-engineering/paths_src_v1/e11_rounds.py)。改回原生 45 词形状，完整做归一化、注意力和输出。换入前缀只决定 K/V，末词始终由自身历史计算。四个开发模型的全不换、全换和五项混合对子程序均误差零。[数值记录](/data/250010109/MoE_Router/experiments/1216_condition_loop/local-engineering/swap3/)。不降低门槛，不用短测回答机制问题。[分轮检验哈希](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e11-rounds.sha256)。

E05 尚未读到训练结果。冻结[补充审计](../../experiments/12_attention_update_allocation/E05_condition_updates/audit_plan.md)与[哈希](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e05-audit.sha256)。核查练后即时和间隔后的变化、旧题附加代价，以及去掉理想例外身份后的真实输出。无论哪一种更新表现好，去掉先验后仍能调用才值得讨论部署。

## 01:41–01:43　先列组会图要回答的问题

[前版建议](../../../../../daily_research_reports/1216/meeting_report/attention/progress.md) · [当日交付目录](../../../../../daily_research_reports/1216/meeting_report/condition_loop/)。以下只定读法，不预设结论。每图限同一任务和时点，主图只放独立确认数据。共同单位是独立世界，单个格子和一张表中的多种问法都不能放大样本量。横轴若为世界则按种子编号，若为轮次或曝光则按原时间顺序。色深不替代数值，配对差保留零线。

1. P0 用第 8,192 步常规题同表切换，横轴独立世界，纵轴按条件和任务，双对率 0–100%。低频和短预算对照另列。单条件更难时不能把联合失败归因于组合。开发图作为单独复核，不作为主结论。
2. P1 同一低频问题切分部，只改变下一轮能读到的前缀，列出四轮分别干预的答新口令比例。原文换题和只换口令是两种不同来源。并列对照行命中和答案的变化。若行变而输出不变，不建议按它分发。
3. P2 对同职业的常规放在第 1 批、分散到三批、第 3 批，分别算即时、间隔后、联合截断等待。若前移只改变某个时点的概率，不能归因于更早学会。
4. P3 横轴为相对调步长共享模型的等待差，纵轴为干预方式。并列旧题、末三次联合稳定率和取走特权后的影响。若对照能复现或破坏原任务，不能把节省归因于所选方向。
5. 补充训练横轴为配对世界或训练任务，测目标交叉格有 256 次和 0 次直接曝光时的分部和物品双对。另检验物品单条件同词独立更新。新表规则能复用不等于不必记忆任意新事实。

## 01:45–01:51　E05 开发，口令任务独立确认已提交

[pt-1vql2mw1 执行回执](/data/250010109/MoE_Router/experiments/1216_condition_loop/e05/dev/release/r01/certificate.json) 成功。[登记](../../../../../assets/checks/2026-12-16_cl_e05_dev_r01.json) 含正式 84 个批量或预热状态，工程 11 个。首次整理资产时按编号检索误选其他项目的 E05，哈希核验拦截。改为冻结清单内全路径和哈希同时相同才登记，未改输入、训练与原始结果。

[三档顺序](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e05_dev_r01/p2_mean.csv) · [共享选择](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e05_dev_r01/rates.csv) · [共同训练](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e05_dev_r01/p3_mean.csv)。四个世界 First、Last 主档平均等待 59.25 和 58.61。P3 的 0.10 同档共享为 57.09，O-X 为 42.82，K-H 为 46.04。末三轮稳定 49.4%、44.0%、33.3%。调好共享步长 0.16 的等待为 46.13，末三轮稳定 83.3%。[预设选择文件](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e05-confirm-gate.json) 固定 0.16，[独立输入](../../../../../assets/checks/2026-12-16_cl_e05_confirm_input.json)。

按[审计预案](../../experiments/12_attention_update_allocation/E05_condition_updates/audit_plan.md)用 CPU 只读复核，8.33 秒。[严格检查](../../../../../assets/checks/2026-12-16_cl_e05_dev_audit.json) · [8 份权重逐题核对](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e05_dev_r01/weight_check.csv) · [改门](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e05_dev_r01/gate_audit.csv)。第 32、64 轮，4 世界 × 19 臂 × 192 题，无首选偏差。全职业默认门下 O-X 末次例外准确率从 60.12% 降为 0.60%。这不能判定新模型学不出路由。要把“能否从历史文本获取条件”和“分配后会不会彼此覆盖”分开验证。

E11 [pt-rx66k3tn](/data/250010109/MoE_Router/experiments/1216_condition_loop/e11/confirm/release/r01/status.json) 于 01:45:46 提交。全保留 12 世界和预设五臂。确认 H1 若物品单字段不稳定，则不能用组合额外困难概括。若 H3 对行有小幅改善，仍须看改模型后的口令。因 E11 开发已看到多种结果，补充分轮分析一律单列。

## 01:52–01:54　P3 的追问

[12.06](../../problem_anchors/12_attention_update_allocation/subanchors/12_06_online_updates_anchor.md) · [E06 协议](../../experiments/12_attention_update_allocation/E06_online_updates/protocol.md) · [冻结清单](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e06-freeze.sha256)。看过 E05 开发，尚未用其确认集。预热和首轮过去文本能否产生例外标记，要用真实词序重新识别。若有标记，按镇比同职业集中放置好，先检查只把相同职业分开能否复现。如果简单压低默认词也达到同样精度，停止把更早答对解释成 Attention 的独特作用。若按镇不看例外标记就有用，先检查已知镇词位的限制。不更改 E05 的独立确认。

## 02:00–02:05　事后提问与前置检查

[E06 工程检查](../../../../../assets/checks/2026-12-16_cl_sm06a.json) 上四个小样本两轮可恢复。初始词表误差 4.53e−6，改未来词误差 0，低秩与全矩阵写入最大误差小于 6e−9，条件未被使用时的增量为 0。[读数](/data/250010109/MoE_Router/experiments/1216_condition_loop/local-engineering/sm06a/smoke/2026122800/P3/proof.json)。首轮标记从完整训练词重新读出。工程缩短的前向不用于结论。E06 开发仅已完成预览。

E11 确认前八个 J 的常规题均低于 70%，主问题已不可能达到 10/12 的基础要求。其训练小面板也低。开发与确认的生成器、基础模型、训练及评分文件哈希相同。主问题和所有冻结读数继续。12 月 15 日黄睿钧 13:36、14:06–14:34 追问干预与分轮。12 月 14 日尚老师 19:11–20:18 强调先有能完成任务的参照。

因此另外事前冻结了 [08.05](../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_05_first_read_anchor.md)、[E13](../../experiments/08_common_tail_attention_overlap/E13_first_read/protocol.md) 和 [清单](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-freeze.sha256)。只增加早期的记录和问题各自可见范围约束。相较盲目增加训练步数，此项多出可以分开验证的记录端、问题端、时点、位置数和无曝光对照。若受限模型仍不能按条件作答，停止把这条先验当成充分条件。若能，再在该模型上逐轮换读。新增的是补充诊断，绝不挪入 E11。

## 02:06–02:10　读取程序的核对

[E13 输入](../../../../../assets/checks/2026-12-16_cl_e13_dev_input.json)和[工程](../../../../../assets/checks/2026-12-16_cl_sm13a.json)通过。七个模型同初始权重，8 步验证，14 份检查点。显式加入未来边被拒。按 E13 的逐轮遮罩，全不换、全换和混合路径重放均为零误差。[短测](/data/250010109/MoE_Router/experiments/1216_condition_loop/local-engineering/mask-round/rounds.json)。

E11 的 12 个联合模型已经完成，另四臂仍核对。第 9、12 个联合模型在确认样本中出现高正确率，必须同时展示成功和失败世界。不会用这两个世界替代门槛。正式跨题中心干预之外，同表供体与同义改问的重放直接拷贝原末位，避免减去再加回造成舍入。P2 主档 0.10，P3 按开发结果统一采用 0.16。[确认输入复核](../../../../../assets/checks/2026-12-16_cl_e05_confirm_launch.json)。

## 02:11–02:20　P0 独立确认与 P2、P3 提交

[E11 pt-rx66k3tn](/data/250010109/MoE_Router/experiments/1216_condition_loop/e11/confirm/release/r01/certificate.json) 四卡完成 60 条训练，180 份状态，[登记](../../../../../assets/checks/2026-12-16_cl_e11_confirm_r01.json)。[两批训练核对](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e11_confirm_r01/fit_check.csv) 92 条正式轨迹均同预算、同步长表，16 个 J 的起点和训练摘要各自不同。分部和物品四口令单条件分别通过 12/12、0/12。联合末次常规正确率 41.30%，低频 41.47%，常规超过 70% 的 2/12。含最后一轮行命中门槛只有 1/12。H1 不能把困难归到组合。分部硬筛选比逐条前二多选对 7,485、损失 7,462，离线净增 23 / 98,304。见 [E11 记录](../../experiments/08_common_tail_attention_overlap/E11_condition_loop/detailed.md)。

[冻结换读输入](../../../../../assets/checks/2026-12-16_cl_e11_swap_input.json) 与预览已核对，轮到四卡时按原计划执行。先看原文等效与恢复，失败后不能判干预。H2、H3 仍只在原条件下评。81809 的 8,192 道低频题中 6,082 题第四轮首位行错误但最后词正确。优先看原文只改一词和只改表的路径能否分开，不能用一批中最好的模型代替全部模型。

[E05 pt-u09wqoze](/data/250010109/MoE_Router/experiments/1216_condition_loop/e05/confirm/release/r01/status.json) 已于 02:11:07 提交。复核更新的最小判断是同一步长下与共享模型比较联合达标和末段稳定，随后独立复核门控信息、匹配质量和有无简单替代。

## 02:22–02:26　P3 的时点检验

[E06 配对审计](../../experiments/12_attention_update_allocation/E06_online_updates/pair_audit.md) · [哈希](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e06-pair.sha256)。在 E06 正式训练前规定 H19、H20。早期同职业两种例外可能都要压低默认物品。后期仍共享输入时，错误的输出会不同。若同职业异答案的局部损益在多个世界同向变号，再考虑阶段依赖的分配。若损益不变号或仅有微小差异，直接对照优先。把局部分析限制在同一份共享模型的 O 写入，不能据此重写长期效果。

工程世界直接更改矩阵重放与单独重算写入的物品位置 logits 最大误差 1.25e−14 以内。[三时点核查](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e06_pair_smoke_engA/verification.csv)。程序新增每轮最近三次均通过的比例，前两轮按未达标处理。只用于展示已定义门槛的时间过程，不改 64 轮终点。

## 02:31　P3 事后敏感性检查

E05 确认头四个世界里，O-X 等待 28.27，共享 38.72，末三轮分别 87.5%、89.3%。错配门末三轮 97.6%。这些中途数不用于正式判断，全部 12 个保留。E06 尚未训练。

AI 补充问题是首次达标后反复答错的代价。以同一逐题记录重算。若第 j 轮最后一次新旧未全对，直到训练结束不再出错的首次连续三轮完成时刻为 min(65, j+3)。全程无错取 j=0。历时有限，会偏向靠近末尾的成绩。不给新检验资格。若原等待差在此明显缩小，收窄“更早稳定”的表述。若仍明显缩短，原来的常规、末三轮和全词损失要求照用。用两种算法分别复核 E05、E06，不增加前向或训练。

## 02:36　两条问题各自进入复核

E05 确认 pt-u09wqoze 02:26:26–02:35:59。12 个世界，四卡依次完成。核对冻结资产、模型与原生记录后按 [P2/P3 事前审计](../../experiments/12_attention_update_allocation/E05_condition_updates/audit_plan.md) 执行。保持三条相同例句的先后对照。把训练时的特权门换成默认调用，若首选明显下降，就要限制方法主张。

E11 冻结替换 pt-dotlijk0 02:36 提交。只做 [P1 协议](../../experiments/08_common_tail_attention_overlap/E11_condition_loop/protocol.md) 及事先写明的同表与分轮替换。若只改第三轮末词能换口令而最后一轮单换 Q 不行，进一步看前几轮能否把内容送入末词。若只改 Q 就能改口令，才优先查第四轮匹配。若原始终点恢复失败，先查计算。因 J 主对照仅一个世界过关，P1 的干预结果只能定位。

## 02:38–02:41　P2 分辨率和 P3 反例

E05 确认已通过归档核验。H4 在 0.10 到 64 次只达到 15.7% 和 16.3% 曾达标。主差 −0.13 次。另见 Spread 刚练后答对 36.25%，在三批旧题后为 8.26%。确认 gate 复算第一次与记分同时启动，因 p2.csv 尚未生成而在前向前终止。[错误记录](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e05_gate_deferred_r01.log)。检查严格输入回执后复用，读完已生成的记分表再跑相同代码。87,552 个首选无差异。O-X 例外首选从原门 73.21% 降至默认职业门 1.79%。H5 等待有利而质量不合格。错配门的末三轮优于理想门。按原计划 E06 检查多个例外如何共用分支。H6 也未通过质量。

[问题 12.07](../../problem_anchors/12_attention_update_allocation/subanchors/12_07_replay_horizon_anchor.md) · [E07 补充协议](../../experiments/12_attention_update_allocation/E07_replay_horizon/protocol.md) · [冻结校验](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e07-freeze.sha256)。AI 在看到 E05 后提出。仍只做 P2。若短窗口挡住了顺序效果，延长到 256 次应能看到。若仅分散有用，区分训练历史与同一状态只改一轮。保留 64 次原读数和全部新世界，判据事先冻结。单档无开发选择。独立工程世界检验中点恢复及重放一致后，才执行配对重训。

## 02:46–02:50　P1 首次分轮证据与 P3 质量定位

E11 swap pt-dotlijk0 02:43:54–02:45:41 成功。P1 同表和跨表、16 子集均有原始逐题记录。跨表指向新行相对随机多 5.36 点，但答出新口令只多 0.02 点。全部 12 世界干预两端与本次自然前向逐词分数完全相同。制作实测例子时另查训练评估和冻结评估间的数值边界。两种前向分别以 384 和 256 题成批。98,304 次中 1 次首选不同，同样没答对。原分差约 0.00000143。保留两套原始首选，[交叉核对](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e11_paths_confirm_r01/native_replay.csv)。仅调整展示的跨次一致性检查，所有正式分数及干预内一致性标准不变。

E12 开发 pt-sjp3yka2 于 02:46 左右提交。先验证练习是否需要分部会改变低频切换，再比完全未练过的组合。常规能力不达门槛时不作任务迁移判断。E07 的工程世界同状态重放无差异。e07-confirm 输入登记并完成四卡预览，尚未提交。核对本地注册器时修正查找事件文件需经过 tensorboard 子目录。工程样例的 16 步和 2,240 目标复查通过。远端程序无修改。

**事后定位 E05，事前辅助复核 E06**。2026122702单世界 O-X 整体损失相对主共享高约 0.222，其他 11 世界较小。把每世界第 64 轮 192 句在 14 个位置的损失分别复算。若增量集中在固定模板，限制为模板条件的失配。若主要是物品，回到例外保持。另报告每次留掉一个世界后的均值范围，并不删除世界或重写门槛。用同一程序在 E06 执行。抽查误差超过 0.002 nat 或首选变化时单列。CPU 只读权重和注册输入，限 60 分钟，不训练。

## 02:51　短语质量的复核

E05 逐词分解在 2026122702 显示第 11 个目标 the 的损失 0.06567 → 3.20604，物品本身 0.00775 → 0.00730。新增事后检查使用同一套末轮状态。若偏差源于未见的 enters + collects 组合，三种已练句式下第 11 词的组间差应更小。若所有句式同幅恶化，修正为共同语言能力损伤。只读线下已注册输入和末轮权重，重放原句式复核每世界误差，再分别评价其他句式。沿用原 192 题、97.5% 对 2.5% 权重。E06 在执行前同样约定。训练句式诊断不得替代原留出质量。

## 02:53　P1 互换地址和内容的预期

[交叉供体设计](../../experiments/08_common_tail_attention_overlap/E13_first_read/crossed_read.md) · [冻结校验](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-crossed.sha256)。E11 换表时 V 的第二轮效应明显，K 弱。E13 开发前新增辅助 H24–H26。只在末位第二轮接收来自两个合法改表前缀的四个 K 或 V。若 K 能改去哪一行，V 能改传来的词，异轴组合会给出两个供体都没有作为目标的第四词，同轴会回到原词。若只追随其中一题，不能解释为可组合。先查原样重放与旧机制读数，再评价。既有主实验和选择条件均保持。

## 03:03　从单字段线索回到联合题，同时检验历史标记

E12 开发阶段的四物品单条件低频正确率，原共享约 24%–26%，克隆问题物品嵌入后约 75%–100%。单独分开 K 的初步读数未出现同样提升。[问题 08.06](../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_06_joint_roles_anchor.md) · [E14 联合检索](../../experiments/08_common_tail_attention_overlap/E14_joint_roles/protocol.md) · [冻结校验](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e14-freeze.sha256)。在 E12 开发期间由 AI 提出。预注册 8 个配对处理和 12 新世界，一档固定训练。若独立嵌入的帮助可迁回联合题，才考虑它的角色。若只改 K 好于同位置 V 和邻位 K，才优先研究键。零曝光版本必须另过绝对门槛。

E06 沿用既定的 [P3 辅助协议](../../experiments/12_attention_update_allocation/E06_online_updates/protocol.md)，将人工例外身份改为上轮文本给出的历史标记。分开同职业例外、按镇组织、同量随机位置和简单输出修正分别比较。若按镇无标记也有效，优先避免特权条件。若必须靠标记且简单输出改动同样好，收窄 Attention 特有的解释。

## 03:05–03:07　单条件结果与独立验证

E12 开发 pt-sjp3yka2 完成 36 条。按常规题改物品的双对率，复制嵌入 IU 减 I4 为 +79.51 个百分点，4/4 正向。只改 K 的 IK 减 I4 为 +0.18 点，2/4 正向。未见直接支持“只拆 K 就够”。E12 预定的 12 世界确认输入已登记，所有九臂保留，封存预览完成。E14 在工程世界检查 8 个模型初始词表分数一致，断点恢复通过。E06 开发 pt-il9keqih 已启动。

[同词独立更新后的路径核对](../../experiments/08_common_tail_attention_overlap/E12_condition_reuse/role_path.md) · [校验](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e12-rolepath.sha256)。若复制物品嵌入的效果主要经第一轮 V 到达末词，只开 V 应强于只开 K。若全关仍然同样好，可能作用在训练历史。以八种组合和自然两端复核，先查工程记录，再读 E12 IU 开发和确认、E14 JU 确认。仅做冻结前向。

## 03:09–03:15　开发观察和公共条件的跨表检验

E06 开发 pt-il9keqih 完成，四世界共享步长按既定规则定 0.22。把同职业例外分开与集中，末三轮分别 98.81%、63.10%。不能把差别直接归于同职业干扰。局部同职业异答案每对收益由 6.197 降到 0.099 ×10⁻³ nat，只有 2/4 早正晚负。坚持原定独立确认。开发逐词复算 14,592 条无首选偏差。E06 确认输入登记并完成四卡预览。

E13 开发 pt-qz6ayp3z 启动。Rec 和 Both 在四个开发世界最后一轮都能解决低频题。重读黄睿钧 13:36、14:06 的要求，公共信息必须检验模型是否随之改变，Loop 分析要定位阶段。早于新确认模型训练另定 [H31–H33](../../experiments/08_common_tail_attention_overlap/E13_first_read/shared_change.md) 和 [校验](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-shared.sha256)。在常规表分别求换分部、换物品的平均变化，加给低频原题的末词，考察最终答案和下一轮记录排序。先校验工程数值，再用独立世界。若只能移入同表答案或出现排序变化，不能认定功能跨组合复用。

E12 开发四世界 IU 的小面板上，末词仅恢复首轮物品专用 V，换物品双对率 56.69%。仅恢复 K 为 11.57%，差 +45.12 点，只有 3/4 正向。工程首次误把 64 问当成 64 张表，止于输入数检查。原回执保留在执行盘的 local-engineering/role-01。仅修改工程评估为前 64 问，第二次重放通过。正式不变。

## 03:18–03:22　改写问题，保留事实

E13 开发 pt-qz6ayp3z 四卡结束。28 次训练和 84 份状态通过登记。按角色限制两端和只限记录，开发低频题均全对。只限问题的双对率均值 6.60%，普通共享 22.41%。只限记录时第四轮正确记录最高分占 39.75%，第二轮 99.81%，可见第四轮不能固定当成回答步骤。E12 确认 pt-lphqpnx9 在 03:19:10 开始，保留九种处理和十二个新世界。E13 另外十二个世界的输入登记与四卡预览已完成。

公共变化在 82100 的两次工程复核误差 <4×10⁻⁷。第二次把原始状态的解码距离单独求值，以免遇到恰好相等的情况。4 世界 Both 估计常规换分部与换物品的变化，加到第一轮末词。比等长随机变化多答对 99.52、99.87 个百分点。两种一起换，答出对角格比单改和随机中最强项高 99.30 点。只作开发观察，3/4 通过相应的四个辅助解码门槛。正式复核按 [程序校验](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-shared-analysis.sha256)。

开发结果很强，因而检查固定位置先验。[换语序协议](../../experiments/08_common_tail_attention_overlap/E13_first_read/reword.md) · [校验](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-reword.sha256)。若改语序后按训练文本里的角色词表找词就可以解题，先简化位置条件。若要额外把词放回原来位置的编码，则需区分定位和解释位置。第一次工程检查把提问中的分部别名词表与记录中物品表比较，止于断言。保存 word-01。改成两处物品比较，并核对别名与物品不交。word-02 通过，复原最大误差 1.50×10⁻⁸ 以下。冻结 [程序](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-reword-program.sha256)，随后在开发与确认分别执行。

## 03:23–03:25　定位改写的损伤

H34 开发记录改序且保持两字段位置集合，Both 与 Novel 双对均值维持 100%。H35 两处都改后，按词找条件，Both 和 Novel 的均值分别约 56.01%、33.72%。交换两角色的旧位置编码也能恢复到 100.00%、99.90%。因此不能宣称每个词必须回到自己专属的绝对位置。

[E13 位置的补充协议](../../experiments/08_common_tail_attention_overlap/E13_first_read/position_read.md) · [校验](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-position-read.sha256)。保持改写提问、原样记录，只在第一轮末词收到的两个位置上分别修正 K、V 或共用训练位置的均值。若均值有效，后续可试更简单的共享位置处理。若 V 胜 K，不能归于权重偏差。最初工程回放错误沿用同时反转四行与问题的对照，止于端点核查。保留 position-01。改成仅在提问接收处反转，position-02 完整重放最大误差为 0。按 [程序哈希](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-position-script.sha256) 分阶段执行。

## 03:26–03:39　开发结果和制图审核

只改写提问后，四个开发世界 Both 在首轮找回两个词时双对率 57.64%。仅给 K 恢复相应位置编码为 58.67%。只给 V 恢复为 100%。两词共用训练位置编码平均值也为 100%。V 单改不动当轮注意力权重。这个观察与 H37 的预期相反。保留所有处理，等独立确认，暂不把位置校正迁到训练或部署。

口令逐题回放、跨题干预和例外训练的展示先用工程副本核对。E11 四个起始问题、五个改法、12 世界、16 种轮次共 3,840 个组合查对通过。E05 的 42×19 个等待从 64 轮原始首选和同职业旧题重算一致。修正一个纵轴的文字边界，补上手机导航。16 个首批结果图从表格重建一致。组会初稿、图和完整交互会在其余新世界封存后再核对。

## 03:40–03:49　区分消息到达与可以停止的轮次

再对照会前黄睿钧 14:06 提到的不同阶段。E13 开发的两种模型都能答题。第二轮选对行，不代表此时已经能用原输出层答对。事前保存[提前报词与撤除协议](../../experiments/08_common_tail_attention_overlap/E13_first_read/late_read.md)。工程世界 82100 前 64 问，两条恢复最大误差 2.99×10⁻⁷ 以下，首选一致。检验第一到第四轮直接输出、只撤末词注意力、只撤末词前馈及两项都撤。在相同已会答题模型上再测 E11 留两行的方案。程序在独立数据评分前[封存](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e13-late-script.sha256)。

## 03:50–03:52　区分词的角色与注意力的 K

E12 确认 pt-lphqpnx9 四卡 108 个末步、324 份状态通过。E06 确认 pt-0vdfsrl8 已提交。E12 12 世界，单条件题复制提问的物品嵌入后独立更新，物品双对率从 3.97% 到 69.21%。只改 K 为 1.71%。H9 支持，H10 不支持。撤回提问嵌入后单独恢复第一轮 V，物品双对率比恢复 K 高 44.55 点。9/12 同向，基础能力也只有 9/12 达标，未通过 H30。H7、H8 均有常规题不足的限制。联合题交给已冻结的 E14 另判。[E12 核对](../../experiments/08_common_tail_attention_overlap/E12_condition_reuse/detailed.md)

H38、H39 开发观察。两模型直接停在第二轮时的损失集中在少数世界。把后两次末词前馈全部撤掉，4 个世界低频题依然全对。按原协议保留负例和全部独立数据，不按开发结果筛世界。

## 03:58–04:09　从标记走向只读前缀

E06 pt-0vdfsrl8 四卡于 04:04:29 完成，36 份状态、86 项读数已登记。H11 在同负载下把同职业的例外分开，与尽量集中相比少等 4.87 次，末三轮稳定率高 46.23 点。H13 和 H14 也过线，但带标记的按镇做法未能比所有简单参照更早。H19、H20 的一步解释都没有成立。12 个新世界中，仅 6 个从平均有益变成平均有害。训练收益和最后一次局部反事实分开。显式查表直接得到 2,304/2,304。实际模型先后恢复 43,776 个首选，无差异。

04:05:22 E13 pt-t2n4pzs1 开始。给定两类词位时，看口令词能否先读本行条件。四卡按固定阶段推进。E13 的冻结干预仍须等待它完成。

E06 的 H14 给出一个值得核实的候选。无标记按镇分配从 51.24 次到 36.28 次，最后三轮通过从 52.78% 到 89.09%。但按镇既约束每组没有重复职业，也利用了人造数据的共同偏移。继续从 P3 中拆开这两个解释。[12.08](../../problem_anchors/12_attention_update_allocation/subanchors/12_08_prefix_only_anchor.md) · [独立新规则协议](../../experiments/12_attention_update_allocation/E08_prefix_only/protocol.md) · [冻结清单](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e08-freeze.sha256)。控制十二组容量，打乱职业内的镇对应，另换同职业在不同镇拿到的物品。比较同维随机方向、两个更高共享步长、共享一半和四个学习路由。此项在 E06 后设计。一次四卡作业，仍按原顺序优先完成 E13、E07、E14。

## 04:26 与 08:48–08:58　恢复、首轮记录和位置复核

04:26:53 平台登记 E13 独立确认 pt-t2n4pzs1 成功。四张 5090，84 条训练轨迹。会话中断后于 08:48 接续，核验原有终态、各轮状态与读数。未重启已完成训练。08:49:27 按[原方案](../../experiments/12_attention_update_allocation/E07_replay_horizon/protocol.md)提交 E07 pt-oyper4cp，08:56:30 起运行。E08 已登记 1 个工程和 12 个独立世界，08:51 用工程世界两轮、每轮四个目标检查双规则 18 臂训练、路由、检查点恢复和计数。08:52 备好提交预览。08:57 用独立读数程序核对工程文件。未将工程检查当作确认结果。

E13 先看会前约定的“改了以后，回答会不会变”。首轮同时限制记录和问题，只有 8/12 世界达标。单限记录为 11/12。08:49 后在独立确认题重放常规题的操作和后两轮撤除。两个本地会话回收时返回 143，输出中已有完整终表。另行逐份比对 48 和 24 份数组的哈希、有限性、12 个世界和汇总，重新从逐世界表生成各差，与落盘逐项相同。原样重放无首选漂移。最大误差分别为 7.25×10⁻⁵ 和 3.82×10⁻⁵ 以下。主检验 Both 未达 H31–33。Rec 均过同一数值门槛，保留为补充。

第一轮改写检查在上游写完前开始，读到 82209 Both 时缺文件，位置检查也因依赖中止。[保存中间文件和错误](/data/250010109/MoE_Router/experiments/1216_condition_loop/local-engineering/interrupted-language/)。08:54:55 起按原程序串行重做。先出的 16 份改写数组与重做逐元素一致。没有删选题目或更换种子。08:56:40 左右接续位置干预。假设、对照和门槛均沿用 [E13](../../experiments/08_common_tail_attention_overlap/E13_first_read/protocol.md) 及事前补充协议。

## 09:00–09:05　分批、地址和内容

09:00:32 E07 pt-oyper4cp 运行成功。09:00:40 接续已冻结的 E13 pt-an1aw773，固定 Both 末步做指定轮次替换、K 与 V 交叉供体和撤限制，读数分开。E07 计 120 份正式状态，3,024 次同路径重放无不一致。H21 未通过。H22 在 256 次分散较两种集中平均早 10.00 次，末三轮通过高 4.46 个百分点。H23 只改一轮后下一次例外练后的正确率高 8.37 点。支持“分在不同批影响更新”。没有排除背景句同批所致。E07 不与联合训练直接比较，另见 [E07](../../experiments/12_attention_update_allocation/E07_replay_horizon/detailed.md)。

E13 语序和位置读数重做完成。两处均为 24 个完整模型面板，最大恢复误差分别为 1.15×10⁻⁵ 以内和 0。Both 只改问题，首轮找对条件词仍只有 11.84% 双对率。给 K 恢复旧位置编码为 10.86%，给 V 恢复为 67.07%。原始成功门槛不过，保留为线索。

[08.07](../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_07_record_scope_anchor.md) · [E15](../../experiments/08_common_tail_attention_overlap/E15_record_scope/protocol.md) · [冻结清单](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e15-freeze.sha256)。E13 发现“只限记录”表现较好，存在七臂中事后挑选的风险。按 P0、P1 独立复核，新增同数量两固定词、整行及其零曝光版本。原 E13 判据不更改。若只限整行就可保留效果，可考虑放宽定位。若必须给定两词，先研究如何从文本找到这两个条件。按原资源队列接在 E08 之后。

## 09:06–09:15　新世界预检、E13 交叉替换与报告复核

E15 在编写数据时先核对原始位置，代码以起始词为第 0 个词，四个口令的下标为 7、15、23、31。工程与确认输入 105 个文件，[严格核对](../../../../../assets/checks/2026-12-16_cl_e15_confirm_input.json)完成。82400 上六臂八步，四轮端点和 21 个交叉读数无技术错误。09:07:19 提交预览通过，仍按队列等待。

09:09:21 E13 冻结交叉复算 pt-an1aw773 成功。两端限制的 H18 只有 9/12 正向。H24–26 中两种异轴命中 62.99%、58.64%，同轴抵消 68.24%，未过 70%。[正式复核](../../experiments/08_common_tail_attention_overlap/E13_first_read/detailed.md)。09:09:39 提交 pt-rho4rfti，09:09:54 开始。按 [E14 原方案](../../experiments/08_common_tail_attention_overlap/E14_joint_roles/protocol.md)，联合题检查分开提问词、K、V 后是否真正同时答对两个条件。

E06 组会备答采用首个确认世界最低编号例外及同职业另一条例外。逐条检查发现 504 条里分开时 221 条更快，190 条更慢，93 条相同。补充描述把正反方向与末三轮联合通过分开画出，说明均值由哪些差值构成。只做既有等待时刻的算术恒等核对，不更改事前配对世界的比较或统计单位。6,912 个共享状态首选的重放与末次全处理 43,776 个首选的复核是两套分母，分别登记。

## 09:16　检查共同错答

[Alder 和 Kent 的同职业例子](../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/rules_e06.json)显示，两条在第一个确认世界合在 7 组时，每次给出完全相同的物品，分开后各自成功。E06 的 H49 是看过这两条后提出的描述。E08 的 H50 在提交前固定。按[补充协议](../../experiments/12_attention_update_allocation/E06_online_updates/coanswer.md)区分都答默认、相同非默认、不同且都答对、不同且未全对。若只出现第一类变化，检查重新校准默认词。若共同非默认错误和双题全对都有差再研究条件写入。[协议指纹](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/e06-e08-coanswer.sha256)。不另开训练。

09:33 补充 H49。按世界等权，573 对同职业异答案中有 291 对在集中时同组。末三轮报同一非默认词的比例从 68.15% 降到 0.77%，两题同时正确从 28.78% 到 96.72%。一直不直接同组的 282 对也更常同时正确。不能由这些对照隔离一次碰撞的因果效应。复核第一条示例、逐题首次与末三次、配对原表与汇总表相符。[记录](../../experiments/12_attention_update_allocation/E06_online_updates/detailed.md) · [可重放](../../../../../daily_research_reports/1216/meeting_report/condition_loop/index.html)

## 09:36–09:39　角色副本与回到输入分发

[E14](../../experiments/08_common_tail_attention_overlap/E14_joint_roles/detailed.md) 09:36:01 已在四张 RTX 5090 上成功，96 条正式轨迹，按原始双对数复算。H27 虽然差值 +23.04 点，12 世界中位数仅 1.29%，准确率合格仅 3 个。H28 未过，H29 无合格基础。H30 外推 7 个世界正向，首轮单恢复 V 比单恢复 K 高 17.09 点，未过。两端全部复原。说明只在问题端增设一份参数不够。

09:36:18 提交 [E08](../../experiments/12_attention_update_allocation/E08_prefix_only/protocol.md) pt-2wtoo3io，09:36:25 开始。在每个职业内轮换例外答案，破坏镇内偏移但保留物品次数。如果按镇仅在原任务更好，放弃一般性分镇解释。如果大步长或学习分配追平，降低固定方案应用优先级。按 [H50](../../experiments/12_attention_update_allocation/E06_online_updates/coanswer.md) 检查同一对的错答。

## 09:41　高响应方向与源句步幅

[12.08 补充复核](../../experiments/12_attention_update_allocation/E08_prefix_only/source_match.md) 记录检测 H51、H52。E08 在运行中，进度和均值训练日志已看，逐组评估未取。若让同一句话上的写入严格相同后，留出措辞仍然受益或同镇常规变化更小，再讨论输入方向的迁移价值。若方向不能稳定改善则优先检查更新幅度。只读预热状态和方向，复算后丢弃每个反事实，原预设保持。

## 09:50–09:52　不提供例外标记的复核

09:50:27 [E08](../../experiments/12_attention_update_allocation/E08_prefix_only/detailed.md) 成功，12 个共同预热起点，432 条正式轨迹。H41、H43 在两个版本都过。H42 未过。H40 原版过，交换版比 D22 整句多 0.0362 nat，保留该失败。H50 只在原规则两差都过。H51、H52 均未稳定过。工程先在独立的 2026123100 验证只动写入的完整前向。按 [等量比较](../../experiments/12_attention_update_allocation/E08_prefix_only/source_match.md) 留下逐句结果。按[整句审核](../../experiments/12_attention_update_allocation/E08_prefix_only/loss_audit.md)定位 14 词的贡献及跨世界稳定性，不更改原始门槛。

09:50:39 已提交 [E15](../../experiments/08_common_tail_attention_overlap/E15_record_scope/protocol.md) pt-xycb5it3，重新检验只让每行口令首轮接触两个条件的候选。若整行保留，减弱为句界限制。若只在指定词位成功，先研究怎样找词。

## 09:58–10:00　先区分两种同组成员

09:57:57 平台启动 pt-xycb5it3，四张 RTX 5090 进程已报告环境。[E08 原规则与交换规则](../../experiments/12_attention_update_allocation/E08_prefix_only/old_collisions.md)中，H41 通过而 H50 跨规则没有同时过。事后检查 H53。将同一道题在三种随机分配中的同职业成员区分为旧句与例外。如果只碰到同职业旧句也延迟，就优先控制旧句。若没有，先查例外彼此。

## 10:01–10:05　固定更新分组，再决定停哪几句

[H53](../../experiments/12_attention_update_allocation/E08_prefix_only/old_collisions.md) 对同一例外只比较换组后两个状态都出现的题。309 条只遇同职业旧句时平均多等 16.49 或 18.30 次，均为 12/12 世界同向。另 82 条只遇同职业例外时多等 1.62 或 2.10 次，两个区间均跨零。两个子集不同，不直接比较数值。AI 再核对 1215 会前 13:02–14:34 与 1214 主讨论 18:23–20:18。应测试改计算有什么用，也应检查不用理想标签能做到哪一步。

[12.09](../../problem_anchors/12_attention_update_allocation/subanchors/12_09_regular_write_anchor.md) 与 [E09](../../experiments/12_attention_update_allocation/E09_regular_write/protocol.md) 在新的 12 个世界只改旧句反向。在一组一批中停同职业常规或等量其余常规。若相当，削弱特定冲突解释。若特定停写有效，看能否只按概率操作。保留整个训练质量代价。完成后停止这轮 P3 扩展。

## 10:05–10:08　E09 输入、预检和判读

读入已登记的 data_cl_e09_confirm_20261216_v1。独立工程种子只测 2×4，另有 256 步共同预热。CPU 两版本通过。单例同键有效步与纯共享最大差 1.49e−8，旧句停写和不停写的其余参数当步最大差为 0。由另一套组内计数实现复查所有停止位置并用首选复核 2,352 个工程读数，不纳入科学统计。[预览](/data/250010109/MoE_Router/experiments/1216_condition_loop/e09/confirm/release/r01/plan.txt) 核对 4 卡 5090、Reserved、一个节点和 180 分钟上限。等 E15 退出再提交，资源不会重叠。

## 10:18　切换到反向验证

[pt-xycb5it3](/data/250010109/MoE_Router/experiments/1216_condition_loop/e15/confirm/release/r01/certificate.json) 10:18:13 完成，72 条正式训练、216 份状态和 798 个分析成员，工程状态 12 份另计。输入和输出严格检查后从每个词的首选、表格、同问题的两个改法重算 E15。

10:18:29 提交 [E09](../../experiments/12_attention_update_allocation/E09_regular_write/protocol.md) pt-3tk9evfe，10:18:42 启动，单节点 4 张 RTX 5090 Reserved。工程种子再次检查恢复和梯度，12 个新世界由 4 张卡依次覆盖。

## 10:19–10:23　复查并列和 Loop 时间

[E15](../../experiments/08_common_tail_attention_overlap/E15_record_scope/detailed.md) 384 题批量的终点评估对比 256 题批量交叉替换，在 98,304 道题上有 1 件首选差异。第一版严格同词检查如实停止。[保留记录](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/e15_score-check_v1/output.txt)。世界 82408 第 7966 号，前两词分差约 0.000005。同批量的原生、四轮恢复和交叉路径一致。改用既有跨批并列核对并用两个版本重算。九个差、区间和门槛完全相同。原始权重、词表首选、阈值均保留。

首轮限制记录 85.39%，普通 12.20%。H44、45 过，46、47、48 未过。固定第二轮组合 45.11%。逐世界看第二、第三轮峰值不同。10:22 提出 [用常规题定轮次](../../experiments/08_common_tail_attention_overlap/E15_record_scope/when_to_read.md)，两批旧权重、新表，事后 H59 与 H60。若常规题选择的轮次优于两种固定位置，改用计算发生时间组织比较。若仍不能拼出第四个答案，对 K、V 分工只保留单项的差。

## 10:24–10:32　新表重新定位口令读取

[08.07](../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_07_record_scope_anchor.md) 的[计分记录](../../experiments/08_common_tail_attention_overlap/E15_record_scope/detailed.md)和[新表复核结果](/data/250010109/MoE_Router/experiments/1216_condition_loop/analysis/timing_all_confirm_r01/decisions.json)。36 个已有模型各用 3,072 道新常规题定一次轮次，再用 4,096 道互不重叠的新低频题检验。E15 和 E13 只限记录分别有 7 和 9 个模型选第二轮，其余选第三轮。跨两种信息的第四格命中率分别 81.66% 和 91.22%。H60 两批均过。相对统一第二轮只有 5、3 个世界提高，区间下限均为 0，H59 未过。零曝光为 69.64%，两项都未过。保留原固定第二轮的 H48 结论。

首个[展示导出程序](/data/250010109/MoE_Router/experiments/1216_condition_loop/local-engineering/demo-assertion/)误要求同一表四种模板的每个词完全相同。保留失败记录。改成逐一核对四条记录的分部、物品与口令，并检查问题指向和四个不同答案。[最终导出](../../../../../Projects/small-model-moe/code/1216_condition_loop/phase_examples.py)核对 576 道题。新表作答、轮次选择和计分均未变。

## 10:33–10:38　训练完成，补查旧题失准

[pt-3tk9evfe](/data/250010109/MoE_Router/experiments/1216_condition_loop/e09/confirm/release/r01/certificate.json) 10:33:37 完成。E09 672 条轨迹全部纳入。预设比较中，同职业分开在两个版本都省次数，交换版本常规物品损失多 0.0165 nat，超限。同批同组停写不支持“旧题只要同职业就应该停掉”的解释。[分支关闭复查](../../experiments/12_attention_update_allocation/E09_regular_write/retention_check.md) 只读两份权重，检验终点能否立即恢复。第 46 轮仅有预测，不能在该轮关闭分支。

## 10:40–10:43　失准时点

[CPU 检查](../../../../../Projects/small-model-moe/code/1216_condition_loop/health.py) 精确重现 258,048 个中点和终点的首选。留出措辞旧题正确率曾跌破一半的有 38/672 条轨迹。三条末轮仍不足九成，关掉条件输出都不能恢复。世界 109 交换版第 46 轮所有旧题报 depot，保存的评估只有词和损失。已知结果后指定 [四例逐步重放](../../experiments/12_attention_update_allocation/E09_regular_write/step_replay.md)。[12.09](../../problem_anchors/12_attention_update_allocation/subanchors/12_09_regular_write_anchor.md) 反向干预的事后复核。若只写 D 足够造成当步损失，先查其步长。若共享部分就够，先查共享训练。若原值不可重现，保留末次诊断。沿用四卡执行授权。

## 10:45–10:49　原路重放与最后一个归因检查

首次准备预览时工程样例路径漏写 smoke 子目录。r01 没有提交。保留目录，核对四例并在 r02 提交。[pt-9nsg6tk4](/data/250010109/MoE_Router/experiments/1216_condition_loop/e09/audit/release/r02/certificate.json) 在 10:45:49 至 10:47:39 运行，四卡 5090 Reserved。4 条原轨迹的 28 个配对模型同步重放，合计 7,056 步。1,934,784 个检查值全部相同。四例最大步的 16 种分组开关和两个缩步对照共 13,824 个首选经 CPU 重算，全相同。四例都不支持 H61。共享参数单独改动足以造成该步的失准。不能据此否认此前分支影响了训练过程。针对同一批已固定时点做[词位重放](../../experiments/12_attention_update_allocation/E09_regular_write/word_replay.md)。若其他词单独也会造成失准，后续调整学习率要兼顾整句各项。

## 10:49–10:52　按位置重新求导

[原始批次与梯度](../../experiments/12_attention_update_allocation/E09_regular_write/detailed.md) · [重新计算](../../../../../Projects/small-model-moe/code/1216_condition_loop/step_sources.py)。第一次检查把重放输入误写成单独的数据标识，检查器拒绝，在该次检查中没有计算。改为读取原始 E09 的输入、检查点与评估，追加 audit 的状态与分析，两类均通过严格检查。按整句原分母分两份或十四份重建参数。最大绝对差小于 0.0000022，旧题损失均值差小于 0.000063 nat。第 11、12 例用物品梯度即可重现大幅退化。第 01、09 例单独使用物品梯度反而都能令 150 道旧题答对。H62 不普遍成立。逐词扫描发现第 5 和第 8 处在后两例有关键影响。属于四个指定异常的当步诊断。

## 10:52–11:09　回到会前两项问题

重新核对[黄睿钧 13:02、13:36、14:06 和 15:38](/root/.codex/attachments/f15074d1-9444-44ac-ae47-5e93be27be3e/1215-会前对接-1.md#L135)和[尚老师 18:23、21:39](/root/.codex/attachments/f15074d1-9444-44ac-ae47-5e93be27be3e/1214-小模型训练10-主讨论-勘误转写稿.md#L167)。提出问题的时间与实验设计的归属分开。

1. **共同成分与长尾。** 现有证据支持先按当前任务找出可以换对象再用的计算。用给定条件做碰撞控制能让合成例外较早学会。不能按频率统一决定谁不应更新。能否从无标注文本找出条件、与调过步长的共享及学习路由公平比较，都还未知。
2. **Loop。** 首轮先让一条记录接触自身的两个条件，在新世界复现。接收改过的口令可能在第二轮，也可能在第三轮。末轮排名、键的作用、参数实际怎样更新和最终的训练收益分开。普通训练能否自行学出词位仍未知。
3. **下一项取舍。** 在开发世界优先比较主干稳定性，再把三种分组和相同句子的不同分批交叉。Loop 另做换序和可学习定位。尚未启动这些建议。所有科学判断待研究者裁定。没有新增远程任务或常驻服务。

[组会索引与十个问题、方案、短版和复核](../../../../../daily_research_reports/1216/meeting_report/condition_loop/README.md) · [执行清单](executions.md) · [离线读本](../../../../../daily_research_reports/1216/meeting_report/condition_loop/index.html) · [组会 Skill](../../../../../.agents/skills/research-communication/references/meeting.md)。

## 11:13　复核离线交付并结束本轮

[19 次执行](executions.md)均已结束。18 次成功，1 次开发失败已留痕并重跑。十组正式方案各有独立确认记录。[分析清单](/data/250010109/MoE_Router/experiments/1216_condition_loop/registry/analysis_cl_derived_20261216_v1.json)封存 704 个文件，另有[严格检查](../../../../../assets/checks/2026-12-16_cl_derived.json)。交付引用的 228 份来源已逐项比对摘要。

[组会离线包](../../../../../daily_research_reports/1216/meeting_report/condition_loop.zip)另解压到空目录。压缩校验、包内文件散列、当日登记与离线复算均通过。97 张图共 15,824 个图表数值。单页讲义、26 页投影稿和可切换读本从[同一入口](../../../../../daily_research_reports/1216/meeting_report/condition_loop/README.md)进入。手机和桌面视口均复查。离线包不含原始模型。训练记录和项目代码从仓库访问。未提交、推送或外发。
