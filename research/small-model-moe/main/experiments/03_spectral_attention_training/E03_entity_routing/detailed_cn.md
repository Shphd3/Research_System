# E03 执行与逐项证据

四个族分别重抽人物、两跳实体和属性。训练、验证、测试分别有 16,000、2,048、4,096 题，档案指纹独立。每道测试题在原始、额外 128 词元、额外 256 词元三种距离下都有五份文本，包含修改关键属性、修改无关属性和精确对齐编辑位置的参考。16 个候选答案均通过 Qwen 分词校验。相同问句内候选等频，只看问句的最终答案最优准确率为 25%。[数据指纹与验证](/data/250010109/MoE_Router/experiments/1202_entity_routing/data/data_audit.md) · [方法和模型接口](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/methods_1203_cn.md)

| 模块 | 执行与复核 |
|---|---|
| 冻结路由先导 | 取完整答前前缀的 L13 末位置，13,716 道高频两档用于拟合，1,024 道稀有题测外推。线性读出总体 68.65% [21.59%, 99.35%]，只给问句重拟合后为 23.44%。原始、去均值无监督四簇的选择性差分别为 +8.80 [−9.24, +23.49]、+12.96 [−8.24, +26.36] 个百分点。[统计原表](/data/250010109/MoE_Router/experiments/1202_entity_routing/data/routing_probe_metrics.csv) |
| 十层微型从头训练 | 宽 256，4 头。按学长补充的零基层号使用 L0–L5 Producer 与 L6–L9 Consumer，缓存取自 L5。每组每个种子均用 5,619,248 个非填充前缀词元、32,000 个监督词元，训练 1,000 步。10 个对照均有 17,628,448 个每题活跃参数。组间前馈宽度和总参数随架构而异。真族正交 Q/O 与单路共享 KV 在 3×1,024 次稀有题关键编辑上均为 0 次双对。[逐组成绩](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/micro/results_cn.md) |
| 自动路由与谱 | 无标签热身聚类在 200 步的 Producer 残差上拟合球面四簇。G4 对 G4free 的 Q 右子空间重合差为 −0.06785 [−0.06875, −0.06651]。16 个微型 Consumer 层和分支补丁的全主干 FP32 同时区间均跨零。未观测到跨层可归因的前提读取。[谱与相变原表](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/micro/analysis/phase_all_windows.csv) · [补丁原表](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/micro/analysis/patch128_fp32trunk_simultaneous16.csv) |
| 0.6B 共同课程 | 原模型有 596,049,920 个参数，冻结主干，L12–L17 的秩 16 Q/K/V 适配可训练 688,128 个参数。三个种子各在第 100 步通过验证门槛。全验证集第一跳四选 98.81% [98.24%, 99.37%]，课程中未见的稀有问法 97.14% [95.96%, 98.44%]。后续组起点已过 70%。[课程复核](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/qwen/course_validation_ci.csv) |
| 0.6B 迁移 | 六个组共用对应种子的课程权重，再训练 400×32 题，每题激活 155,692 个可训练参数。真族 Q/O 对共享 Q/O 的原距稀有关键双对差为 +0.26 [−1.50, +2.18] 个百分点，对自身同负载随机为 +0.75 [−0.78, +2.25]。学习门控对自身随机为 +2.64 [−1.43, +7.24]。确定性专家选择在每个种子上呈单叶，训练期抽样均有四叶。所有组的 Wiki NLL 均高于原模型，真族模型在 Wiki 上用学习门控作代理，另存强制逐叶结果。[迁移配对表](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/qwen/paired_differences.csv) · [语言保持](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/qwen/wikipedia.csv) |

种子为 17、29、43，主要架构差值保留种子／族与同一道题的配对，对种子和规则族做 1,000 次重采样。Wikipedia 对同一批词元配对并按九个细域重采样。主分数采用最终完整词表的 FP32 投影，再从指定候选中择优。同一隐藏状态的独立候选点积在微型 1,843,200 次比较中有 9 次近并列分歧，在迁移 1,290,240 次中有 1 次，其频次为 3，均不影响短距稀有主比较。[独立复算](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/independent_controls/verification_cn.md) · [全部分组与置信区间](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/comparisons_1203_cn.md)

四份 reserved H100 任务全部正常退出。实际执行 30 次微型训练、3 次共同课程和 18 次专家迁移。等待整卡调度时，开发机 H100 分区接替一个设备，共完成其中 13 次。排队和运行记录按物理设备分开，各组的数据效率按词元计。独立重载 51 个终点和 3 个聚类编码器，共 54/54 成功。活跃权重匹配没有消除额外冻结编码器的推理成本。[设备与任务编号](/data/250010109/MoE_Router/experiments/1202_entity_routing/receipts/execution_certificate.md) · [运行及配置](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/run_inventory.csv) · [权重与 SHA256](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/checkpoint_inventory.csv) · [严格重载](/data/250010109/MoE_Router/experiments/1202_entity_routing/receipts/checkpoint_reloads.csv)

原文案例包括四种检索关系各一条高频和一条稀有题，保留真实证据句、编辑、候选概率和实际叶号。[逐题案例](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/cases_1203_cn.md) · [结论](summary_cn.md) · [协议](protocol.md) · [执行日志](../../../explore/1202_entity_routing/log.md)
