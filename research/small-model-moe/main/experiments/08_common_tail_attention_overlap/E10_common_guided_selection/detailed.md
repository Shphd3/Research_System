# E10　分部选择与低频口令检索的开发验证

[问题 08.02](../../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_02_common_guided_selection_anchor.md) · [冻结 Protocol](protocol.md) · [结论](summary.md) · [变更记录](../../../explore/1215_common_guided_selection/log.md) · [切换实测问题](../../../../../../daily_research_reports/1215/common_selection/index.html)

## 1. 先判断数据能回答什么

**两个开发世界均未通过第 13 节的基础门槛。** 单卡作业正常结束。开发数值只作诊断。未生成确认集。研究者尚未裁定科学结论。

| 范围 | 要求 | 实际情况 | 状态 |
|---|---|---|---|
| 训练起点与预演 | 四臂各 8 步，同构三组同起点，恢复逐步一致 | 远端全部通过。每臂 512 个有效目标 | DONE_VALID，工程 |
| 正常训练 U | 各 1,024 步，65,536 个答案 | 两个世界都完成，逐步损失有限 | DONE_VALID，工程 |
| 开发准入 | 每世界常规证据命中 ≥50%，答案 ≥70% | 两项均低于要求 | FAILED |
| H2 证据选择 | 同一模型，第三轮四选二，第四轮二选一 | 已测 U，未取得正式比较资格 | DONE_EXPLORATORY |
| H3 信息使用 | 分部可换，物品保持，原文变化能驱动选择 | 两世界都不满足 | INVALID，诊断保留 |
| H1 与 Dense 复核 | 普通组先通过准入 | P、C、D 仅完成工程预演 | BLOCKED |
| 12 个独立确认世界 | 通过开发准入 | 未生成，未训练，不计算确认区间 | BLOCKED |

## 2. 实际模型和数据

固定 [Protocol 第 5 至 10 节](protocol.md#L56)。随机初始化两个普通组 U 模型。每个模型有 92,256 个可训练参数。一个单头块重复四次。宽度 96，前馈中间宽度 192。四个投影均为 96 × 96。词嵌入与输出头独立。四层独立模型只做了工程检查。

每题 45 个输入词。表中两个分部各有两个物品。四个口令互异，逐表抽取。模型只看前缀，预测第 46 个词。常规的 96 种组合每种直接问 672 次。低频的 32 种组合每种问 32 次。每个分部和物品的边际次数配平。组合的直接监督次数和出现在表内的次数共同变化。无法把频率差异全部归于前者。

每世界读取 2,949,120 个前缀词。训练流顺序读一遍。每步 64 题，无累积。只优化末词交叉熵。AdamW 无权重衰减。前 32 步升至 0.001，余弦降至 0.0001，梯度范数上限 1。关闭 TF32，使用 FP32。冻结第 1,024 步的权重。未挑选中间最优点。

## 3. 原生任务先失败在哪里

证据命中取第四轮末位查询在四个口令位置中分数最高的一行。答案取原始全词表概率最高的词。这两种读数可以不同。常规每世界 6,144 题，低频每世界 4,096 题。

| 世界 | 常规证据 | 常规答案 | 低频证据 | 低频答案 | 末批训练 CE | 常规留出 CE |
|---|---:|---:|---:|---:|---:|---:|
| 81001 | 1,527 / 6,144 | 1,553 / 6,144 | 999 / 4,096 | 1,064 / 4,096 | 1.4880 | 1.4618 |
| 81002 | 1,558 / 6,144 | 1,644 / 6,144 | 1,010 / 4,096 | 1,057 / 4,096 | 1.4505 | 1.4474 |

原始输出见 [81001](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/81001/U/readout.json) 和 [81002](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/81002/U/readout.json)。常规题已做不稳，因此长尾题接近四选一不能说明长尾比常规更难。

### 事后诊断一　会找口令，能按条件选吗

[81001 冻结重放](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/diagnosis01/81001.json)和 [81002 冻结重放](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/diagnosis01/81002.json)共复现 20,480 次原生首选，和远端逐题一致。最大逐题 CE 差低于 0.000005 nat。所有题的全词表前四名都恰好是表内四个词。它们的总概率在两个常规面板平均为 95.03% 和 95.58%。

设四个口令组成集合 \(S\)，正确答案 \(y\in S\)。按每题计算，再取均值。

\[
-\log p(y)=-\log p(S)-\log\frac{p(y)}{p(S)}.
\]

第一项惩罚把概率给了表外的词。第二项检验模型能否在四个口令中选准答案。表内均分的参照为 \(\log 4=1.3863\) nat。分解使用每题对数，不能直接对平均概率取对数。

| 世界 | 常规总损失 | 分给表外的代价 | 表内选择损失 | 原训练流常规答对 | 恢复训练问法后的常规答对 |
|---|---:|---:|---:|---:|---:|
| 81001 | 1.4618 | 0.0510 | 1.4108 | 16,803 / 64,512 | 1,555 / 6,144 |
| 81002 | 1.4474 | 0.0452 | 1.4022 | 16,833 / 64,512 | 1,643 / 6,144 |

直接回看训练题也只答对约 26%。在同一张留出表上把 What 和 Which 调回训练搭配，准确率变化均小于 0.04 个百分点。换措辞难以单独解释这次失败。该分解反映预测结果，不能直接定位参数中的原因。

### 事后诊断二　只换问题，模型会换答案吗

固定表、物品、记录顺序、问法和别名序号。每对只换分部。物品对照另从每道题出发，只换成同表另一个物品。两列分母不同。

| 世界与频率 | 分部题对数 | 第三轮换组 | 最终换答案 | 两问都对 | 换物品后换答案 |
|---|---:|---:|---:|---:|---:|
| 81001 常规 | 3,072 | 0 | 23 | 1 | 36 / 6,144 |
| 81002 常规 | 3,072 | 0 | 61 | 4 | 66 / 6,144 |
| 81001 低频 | 2,048 | 0 | 10 | 0 | 11 / 4,096 |
| 81002 低频 | 2,048 | 0 | 46 | 3 | 28 / 4,096 |

作为反例，81001 的常规题第 2202 和 2206 题问同一张表里的包。Port 指 Birch，答案为 silver。Valley 指 Glen，答案为 pink。模型两次都答对。第三轮按 G 选出的两行完全相同。原生模型仍能从其他位置和残差中取信息，离线选组结果不能代表全部计算。[原始问题](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/inputs/dev/81001/regular.npz) · [逐题输出](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/81001/U/retrieval.parquet)

## 4. H2 的每一步

H2 预测先选分部能提高低频证据命中率。若先选分部稳定丢掉更多正确证据并降低最终命中，就与预测相反。

每世界有 4,096 道低频题。G 代表按分部平均分保留两条。F 代表逐条取前二。G 与 F 都用相同的第四轮查询二选一。答案复核只遮盖第四轮末位对淘汰口令的读取。每列分母都是该世界的全部低频题。

| 条件 | 81001 证据命中数 | 81002 证据命中数 | 81001 答对数 | 81002 答对数 |
|---|---:|---:|---:|---:|
| 原生四选一 | 999 | 1,010 | 1,064 | 1,057 |
| G 自选分部 | 1,054 | 992 | 1,031 | 1,096 |
| F 直接筛选 | 992 | 977 | 1,034 | 1,035 |
| O 给对分部 | 2,032 | 2,014 | 1,543 | 1,588 |
| M 对调分部得分 | 978 | 1,022 | 1,047 | 1,016 |
| S 按位置分组 | 1,040 | 999 | 1,061 | 1,078 |

**复算 81001。** G 保留正确证据 2,048 次，其中命中 1,054 次。相对 F 救回 352 次，丢掉 290 次。两种算法都给出同一结果。

\[
\Delta=\frac{2048}{4096}\frac{1054}{2048}-\frac{992}{4096}
=\frac{352-290}{4096}=1.514\text{ 个百分点}.
\]

81002 保留 2,048 次，命中 992 次。救回 372 次，丢掉 357 次。净差为 0.366 个百分点。F 减 G 的低频答案 CE 为 0.00410、0.00313 nat。即使数值为正，也无法说明 G 利用了问题中的分部，因为同一张表换分部时，G 从未改选。正式投入门槛依赖 12 个确认世界的区间，本次不适用。

**事后对称检查。** 已知正确分部时，第四轮分辨物品的低频命中率是 49.61% 和 49.17%。反过来只留下正确物品，区分分部的命中率是 2,048 / 4,096 和 2,049 / 4,096。两种选择都接近二选一。后者只复用已有位置分数，未重算答案。[独立复算](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/diagnosis01/given_item.json)

## 5. H1 和 H3 的边界

H1 预测其他题多练分部判断会让低频题更早达到 80% 选组准确率。若同等低频曝光下多练组稳定更晚达标，就与预测相反。两个 U 模型都没有连续两段达到 70%、80% 或 90%。P 和 C 未进入配对训练，节省的训练量未知。[学习曲线一](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/81001/U/curves.csv) · [学习曲线二](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/81002/U/curves.csv)

H3 预测替换第三轮写入的分部信息会让第四轮更常转向另一分部的同一物品。有效替换后若定向改选率稳定低于等幅随机干预，就与预测相反。

| 世界 | 原分部解码 | 原物品解码 | 替换后新分部解码 | 原文换分部后目标行命中变化 | 定向改选减随机 |
|---|---:|---:|---:|---:|---:|
| 81001 | 50.12% | 50.34% | 49.98% | −0.024 个百分点 | +0.329 个百分点 |
| 81002 | 50.05% | 48.63% | 50.00% | 0 个百分点 | +0.039 个百分点 |

两世界均低于 80% 解码和 10 个百分点的原文响应要求。干预没有通过验证。无法判定跨轮信息是否被使用。每题 32 个随机方向不增加独立世界数。[交换结果一](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/81001/U/swap.json) · [交换结果二](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/81002/U/swap.json)

## 6. 执行证据和复查路径

- [冻结协议副本](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/release/dev/protocol.md) · [提交文件摘要](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/release/dev/code.sha256) · [输入清单](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/inputs/dev/manifest.json) · [运行环境和完整启动命令](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/certificate.json)
- [本地工程检查第一次失败](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/checks/cpu01.log) · [修复行号预期后重验](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/checks/cpu02/smoke.json) · [首次提交因配额失败](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r01/acp_receipts/submit-cgs1215-dev-r01-20261215T151525Z.json)。两次提交的代码摘要一致。r02 预览文件只保存了资源部分。实发命令已按平台记录与首次预览逐字核对，只有尝试编号变更。
- [单卡提交](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/acp_receipts/submit-cgs1215-dev-r02-20261215T151621Z.json) · [完成状态](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/acp_receipts/pt-ko4j7kc4-151812.json) · [持久日志](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/acp_receipts/pod/cgs1215-dev-r02-20261215T151649Z.log) · [远端预演](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/smoke/smoke.json) · [开发日志](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev.log)。2026 年 12 月 15 日 UTC 15 时 16 分 47 秒至 15 时 17 分 59 秒，Reserved H100 80GB 一张。普通组各用时 23.08、22.89 秒，含曲线与保存。每条轨迹核验七项训练指标，各 1,024 个事件。
- [工程状态 27 份](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/registry/engineering-members.json) · [开发状态 66 份](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/registry/dev-members.json) · [访问快照](../../../../../../assets/checks/2026-12-15_e10_r02.json)。输入 ID 为 `data_e10_selection_dev_20261215_v01`。工程和开发状态分别为 `ckpt_e10_selection_engineering_20261215_r02`、`ckpt_e10_selection_dev_20261215_r02`。逐文件复验 SHA-256。每个开发世界 33 个检查点，其中 5 个含优化器、计数、调度位置、随机状态与数据游标。仅工程步 4 实际演练了恢复。
- [逐世界汇总](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/worlds.csv) · [阶段判读](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/decision.json) · [逐题输出二](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev/81002/U/retrieval.parquet) · [结果摘要校验](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/analysis.sha256)。前两文件是运行后按原规则复算。未将事后诊断写回冻结预测。
- [项目源码](../../../../../../Projects/small-model-moe/code/1215_common_guided_selection) · [远端使用的版本](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/release/dev) · [补充分析](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/analysis_code)。归档版本含单头块。后续项目源码修正了确认输入的目录解析，不影响已运行的开发任务。复查使用原始执行包和指定读数，禁止覆盖首次运行。重建实测页可运行下列命令，输出另存。

~~~bash
code=Projects/small-model-moe/code/1215_common_guided_selection
run=/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02
python "$code/make_page.py" "$run" "$run/check-page.html"
~~~

**判断边界。** 这些证据显示两个开发终点都会找出候选，按条件选出其中一个仍很困难。训练时间不足与同时学习两种判断的难度尚未分开。下一项识别性对照见[结论](summary.md)。
