# 12 月 20 日　V6 的写入、历史来源和位置共享

[H02](../../problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [H13](../../problem_anchors/10_loop_mechanisms/H13_kv_grain/anchor_cn.md) · [前期结果](../1220_kv/log.md#L430) · [继承的 E13](../../experiments/10_loop_mechanisms/E13_kv_grain/protocol.md)

## 测量前约定

星宇授权复用 V6-d384 与同宽 Latest 做三项冻结检验。以下为 AI 预期。单训练种子 42，使用现存配对权重和 DCLM，FP32，同篇相减，文档配对重抽 95% 区间。每目标负对数似然增量 d 越低越好。区间跨零不判方向。与旧探索使用过相同文章，属于轨迹内复查。运行前查 [资产](../../../../../.research/runtime/1220_policy/check.log) 和 [指纹](../../../../../.research/runtime/1220_policy/hashes)。先核对原生回放、有限数、步数与目标数。失败停下修正。只用本机一张已有 GPU。

1. 复用第 3000 步及之前的比较。新增 loop_v6d384c_full_{006000,015259,030518}，kv20_dclm_panels 的 test 前 256 × 511。每次只改一个写点。预期只加新值减只重配在 L4 负、L6 正。后期逆转就撤回稳定分工。沿用上次融合值为基准。Latest 无重配门，不定义这一分解。这项不检验 A11 的门份额预测。
2. 同一面板与 30518 步新增 loop_v6d384c_latest_030518。预期 Latest 原生损失高于 V6，反向则不支持融合训练获益。V6 在每次后续写入排除指定历史来源并重归一，逐个测 0/1/2/4。另测只保留 0 与当轮、只用当轮，保留独立 V0 直读。若只保留两端增损上界超过 0.01，暂不推荐删除中间来源。只改已训练模型不能替代重新训练。
3. 第 30518 步两模型按 E13 冻结 128 个历史，测 32 个后续目标。每个写点分别对 K 和实际读出的 V 合并最早 32/64/96/128 个位置的相邻对，节省该侧 12.5/25/37.5/50%。预期 L6 的 V 比 K 更耐受，半数共享反向则不支持。select 前 128 篇选择十侧联合方案。按单项非负损失之和不超过 0.010 nat/目标最大化独立行节省，同量选损伤较低者。预设门槛为本次筛选用，未获研究者裁定。test 后 384 篇复测全部单项和选定组合，联合实测 95% 上界 ≤0.010 才列候选。与同数量均摊比较。无重叠、无自适应重选。该分母为 10 组等宽 KV 的 1280 行，不计重复读取、元数据和算力，不代表实机省显存。

## 执行与核验

[冻结副本](../../../../../.research/runtime/1220_policy/pre.md) · [资产检查脚本](../../../../../.research/runtime/1220_policy/inputs.sh) · [环境](../../../../../.research/runtime/1220_policy/env) · [原始逐目标数组](/data/250010109/MoE_Router/experiments/1220_kv/policy30/) · [架构源码](../../../../../Projects/small-model-moe/code/1219_loop/model.py#L310)。首次临时资产清单漏 projects，补齐后才启动。初值、首批行号、输入哈希一致，配置只差 arms。没有重启训练。

[Neon 没有交付文件](../../../../../.research/runtime/collaborative-coding/CC-3847077AFF/handoff.md)，由 [Sol](../../../../../.research/runtime/collaborative-coding/CC-ABA9405E5A/handoff.md) 接手[历史消融与位置联合干预](../../../../../Projects/small-model-moe/code/1220_kv/policy_slots.py)。[初版测试](../../../../../.research/runtime/1220_policy/ut) 的模拟标量缺特征轴，修正后通过 [12 个回归与 24 个独立掩码对照](../../../../../.research/runtime/1220_policy/regression)。主对话负责驱动、统计与复算。实验一、二用 [stages.py](../../../../../.research/runtime/1220_policy/stages.py) 的 factors latest 和 full。第 1000/3000 步来自 1220_kv/finalA/factors_00{1,3}000.npz。与 [分解代码](../../../../../Projects/small-model-moe/code/1220_kv/v6factor.py) 一致。实验三先执行 [grid.py](../../../../../.research/runtime/1220_policy/grid.py) select，再用 [confirm.sh](../../../../../.research/runtime/1220_policy/confirm.sh) 锁定[分配](../../../../../.research/runtime/1220_policy/choose.py)与[指纹](../../../../../.research/runtime/1220_policy/plan.sha)，运行联合及单项留出。统一用 [统计脚本](../../../../../.research/runtime/1220_policy/summary.py) 和 [交叉核对](../../../../../.research/runtime/1220_policy/crosscheck.py)。一次性运行目录已有结果，不覆盖。

## 已完成的比较

- 实验一 DONE_EXPLORATORY。[逐步结果](../../../../../.research/runtime/1220_policy/factor.json)。5/5 个检查点均为 L4 偏插入、L6 偏重配。30518 步的 256/256 篇方向一致。只加新值减只重配，L4 −0.452218，L6 +0.415280。只重配 L6 增损仍为 0.116642。没有验证门份额能预测分工。
- 实验二 DONE_EXPLORATORY。[干预](../../../../../.research/runtime/1220_policy/slots.json) · [原生训练验证](../../../../../.research/runtime/1220_policy/eval.json)。30518 步，Latest 比 V6 高 0.011519。去掉历史 V0 比原生高 0.724781，保留两端高 0.005170 [0.004362, 0.006025]，低于暂定门槛。后者仅改融合时用到哪些来源。推理时若只持久保存 F，减少来源不必然节省常驻缓存。独立训练两端版未测。
- 实验三 DONE_EXPLORATORY。[完整表](../../../../../.research/runtime/1220_policy/grid.json) · [分配和选择集代价](/data/250010109/MoE_Router/experiments/1220_kv/policy30/plans.json) · [复算](../../../../../.research/runtime/1220_policy/crosscheck.log)。两版各测 5 写点 × 2 侧 × 4 比例。全前缀两两共享时，两版 L1/2/4/6 的 K 均比 V 更敏感，L0 配对差跨零。两版各自选出的组合均保留 K4、K6 和 F6 的全部位置。各对 9,765,625 种单项估计组合重新穷举核对，实测只覆盖入选与均摊两种联合策略。各节省 272/1280 行。V6 的选择减均摊为 −0.028910 [−0.037277, −0.020868]，Latest 为 −0.025658 [−0.033625, −0.018066]。相对原生，V6 +0.010324 [0.006564, 0.014180]，Latest +0.007258 [0.003756, 0.010675]。两组均未达到预定的上界筛选。留出联合增损减单项增损之和在两组均跨零，不能判定显著交互。512 词与短前缀结果不可直接作差。远近位置混杂、读者数、真实显存与训练效应未分离。没有再次挑选方案。

[主表 CSV](../../../../../.research/runtime/1220_policy/results.csv) · [统计输出](../../../../../.research/runtime/1220_policy/summary.log) · [三项离线讲解](../../../../../daily_research_reports/1220/v6_policy/index.html) · [离线验收](../../../../../.research/runtime/1220_policy/view.log)。AI 建议先保留 L6 位置分辨率，单独评估简化跨层来源的价值。研究者裁定待定。
