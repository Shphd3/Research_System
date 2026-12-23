# E22　证据、干预与复算

[摘要](summary.md) · [原协议](protocol.md) · [增补协议](depth.md) · [H22](../../../problem_anchors/10_loop_mechanisms/H22_common_update/anchor_cn.md) · [日期记录](../../../explore/1223_common_update/log.md) · [代码](../../../../../../Projects/small-model-moe/code/1223_common_update/)

## 输入与完成范围

全程仅用本机 H100 MIG。E22 原预算 50 GPU 分钟，增补 45 GPU 分钟。均在预算内结束。没有提交、停止或更改长训。模型主体均冻结。新增拟合仅包括读出器、投影和旧缓存预测器。主脚本峰值分配约 3.49 GB，深度脚本约 9.35 GB。其余脚本未逐进程记录峰值。时间、批次、运行失败和对应日志见[档案目录](/data/250010109/MoE_Router/experiments/1223_common_update/)与[原输入](../../../explore/1223_common_update/assets.json)。

- [原三项](../../../../../../daily_research_reports/1223/meeting_report/common_update/组会简稿.md)和[深度补充](../../../../../../daily_research_reports/1223/meeting_report/common_update/深度研究.md)分别给出比较、分母、反例和判断。两者有重复的网页和旧题，不能合计成独立样本。全套新增干预均为单个接收层。后续状态由模型自行更新。没有替换 Query，没有删除写入或直接控制训练结果。
- P0 涵盖 Base 61,036 和 Full 100、250、500、1,000、3,000、6,000 步，模型内按真实写入选 5 或 10 层。所有已存在的 Full 权重都已计入。早期四步仅测 128 篇网页的定位结果。Full 3,000 和 6,000 为同轨，网页、题目亦相同。不能当作独立种子。
- [65 行总表](../../../explore/1223_common_update/inventory.csv)中 std、last 为题干均值、末位。1、2、3 为学科、分支、考点。K 取位置旋转后，V 为真实写入的原始值，F 为实际融合值，X 为层后残差。w0 至 w9 按 1,024 份题干、逐题位置平均、再平均题与头。L0 的 w0 记作 1。空格为无该项。末位未单独做移除 V0 后的语义探针。
- [1,560 条读出](../../../explore/1223_common_update/depth_probes.csv)的 source 标明直接沿用 E21 还是从旧激活补算。E21 题库 8 个考点各 64 题族，两种表述，拟合和留出各半，异表述训练和评估。各层按相同归一化正则规则独立配读出器。学科、分支、考点的每个节点拟合量不同，横向差值不代表纯难度。原探针的题型内配对自举 5,000 次，平手计半分。原模型选正确项要求分差严格为正。[来源权重](../../../explore/1223_common_update/depth_weights.csv) · [去 V0 均值探针](../../../explore/1223_common_update/depth_no0.csv) · [网页](../../../explore/1223_common_update/depth_no0_web.csv) · [原 E21 模型干预](../../../explore/1223_common_update/../1223_semantic_write/slot_action.csv)
- [520 组重合统计](../../../explore/1223_common_update/all_bags.csv)覆盖 65 写入点、4 对象、原始和去中心两种。MMLU 16 小科 × 32 题 × 前 20 词，每包同一小科八题。五种分包不是五份数据，范围列是最小和最大值。same 为同一小科不同包，inband 为相同大类不同小科，other 为跨大类。K、V、F 各头 128 维，X 整体 384 维，分别取前八维，不把不同宽度的绝对数作公平排名。F0 与 V0 相同。原始分包见[KVF](../../../explore/1223_common_update/depth_mmlu.csv)及各 hidden 文件。
- [156 种单点换读](../../../explore/1223_common_update/read_costs.csv)中 Base 沿用 [H19](../../../explore/1223_common_update/../1222_stage_write/protocol.md) 的 384、256 篇两批原始损失。L2、L3 换 L1，L4–L6 换 L2，L7–L9 换 L4。Full 在 L3、L6、L9 分别换各段第一或第二版。每行的 baseline 是读者原生来源层号。逐层比较时不能混用 H19、E21 和 E22 的样本。E21 的上一版 256 篇与 E22 的 512 篇给出不同的中段效应大小，见[原回退差](../../../explore/1223_common_update/stage.csv)。

## 同一读者的精确操作

[代码](../../../../../../Projects/small-model-moe/code/1223_common_update/depth22.py)在同段的 a、b、t 取两份源与一位读者。原生执行 E 为 Kt 和 Ft。P 在旋转前用拟合集每头去均值协方差的前八个特征向量定义。基础题 1,024 个文本，共 11,808 个有效位置。设两次写入的正交基为 U、V，对 UᵀV 做 SVD，左右奇异向量分别旋转两基，得到成对匹配轴。主角余弦平方均值等于 ‖UᵀV‖²_F / 8。逐轴系数相关是独立网页 512 × 128 个位置的 Pearson 相关，在 4 头 × 8 对轴上取平均。错位用篇内滚动 37 个词，另按篇滚动 1 篇。几何值是固定材料上的描述量。更新能量是四头所有位置平方和之比，按篇重抽。

[效应表](../../../explore/1223_common_update/depth_effects.csv)的 stage 取 1、4、7。E_native 是实测原生 NLL。其余单臂记录相对 E 的增损。原 E22 的 Base 在 L3 原生读 K2、F2，故原 D 与原生一致。增补的 Full 中 D 始终不同于 E。

- A、D 读 Ka、Kb，F 保持 Ft。B、C 只在 Ka 上补回 PΔK 或其正交余项。R 为随机八维，BM、RM 将两种更新缩至逐头逐词较小范数。B_fraction 取 (A−B)/(A−D)，只在分母区间下界为正时列出。B_test90 = (B−D)−0.1(A−D)。无可靠分母时忽略阈值列。Full 主测三段原生 NLL 均为 3.47089。A/B/C/D 的增损依次为前段 0.02119/0.01246/0.00910/0.00479，中段 0.01472/0.01245/0.00559/0.00421，末段 0.00930/0.01157/0.01832/0.02112。第 3,000 步八维在前、中段分别恢复 44.69%、16.28%。
- Fa、Fb 只替换融合值。KFa、KFb 联换两项。用第二版替代第一版的 K、F、KF 收益分别为前段 0.01640/0.06173/0.07849，中段 0.01051/0.05417/0.06353，末段 −0.01182/0.00444/−0.00557。K 和 F 的变化可能相互影响。
- insert = (1−g)Fa + gVb。swap = Fb + g(Va−Vb)。rw = Fb − g(Vb−Fa)。三者都用本层 Kt。insert 与 swap 分别减 Fb 隔离历史比例和当前来源。bIns、bSwap、bRw、bOld 用 Kb 再做对照。保持模型原来的历史槽、V0 直路及当层输出。g 是真实逐头逐词份额。只在融合分支撤去 V0 时，保留其他源重新归一，不令向量直接减去 V0。
- [等幅反证](../../../explore/1223_common_update/depth_match.csv)为事后诊断。逐头逐位置分别计算 insert−Fb 和 swap−Fb，将二者缩到较小的范数后加回 Fb。hist、value 均相对 Fb，hist-value 为直接配对差。不能将相对 Fb 的差当成相对原模型的绝对增损。
- 同题检验用 [6,000 步](../../../explore/1223_common_update/depth_questions6000.csv)与 [3,000 步](../../../explore/1223_common_update/depth_questions3000.csv)的正确选项减错误选项对数概率。单臂记录原生减改动，A-D 表示 D 的分差减 A。先平均两种候选顺序，再在两种措辞上按题族重抽。hits 为 512 份题面。主解释限两种措辞原生都能区分的学科。第 6,000 步考点第二种措辞区间含 50%。题型数仅八种，不能作总体外推。[两种聚类方式](../../../explore/1223_common_update/qcompare.csv)

## 语义与证据边界

逐词任务从 256 篇拟合网页选频率最高的 128 个含纯字母内容的词元，当前与前词分别拟合，去掉每篇第一位，固定岭系数为特征 Gram 矩阵迹的 0.001 倍。测试 256 篇，按篇平均，micro 列按位置。此处 K 使用旋转前。不能把位置旋转后的题干均值读出与该读出直接相减。交换归属用 16 组姓名 × 4 对颜色配置 × 2 种人盒对应 × 2 种盒色对应 × 2 种顺序 × 2 个提问人，按姓名组重抽。保证成对词袋、长度、查询后缀不变，正确答案反转。双对 25% 是独立猜测的参考，实际回答有相关性。连最基本的归属交换都没有通过。补充读出器按姓名组四折，在给定颜色对中预测相对类别，见 [Full](../../../explore/1223_common_update/relation6000.csv)。只限一套句型，不能据此断言模型完全没有组合能力。

原三项的 512 个基础题族、拟合 256 题族、留出 256 题族和新造的 128 对反事实使用不同用途。新增网页与原 E22 主测共用。统计均为逐项区间，多次比较未作家族校正。重合和读出不等于实际读取，固定前向的功能依赖不等于训练后最优。当前证据不决定通用写入间隔，不测真实延迟、显存收益或大奇异值对优化的抑制。

## 复算入口

以下命令从 Research_System 根目录运行，只读取已有数组或重建派生表和图，不会提交训练。独立复核还从 E21 的缓存重算关键分类器。源数据保存在 [执行盘](/data/250010109/MoE_Router/experiments/1223_common_update/)，版本见[原始测前校验](../../../explore/1223_common_update/versions.sha256)、[最终核验](../../../explore/1223_common_update/audit.txt)。原始数组的清单见[归档](../../../explore/1223_common_update/arrays.sha256)。

```bash
source Projects/small-model-moe/code/1223_common_update/env.sh
sha256sum -c "$XE/versions.sha256"
python "$XX/stat22.py" web stage new hold
python "$XX/depthstats22.py"
python "$XX/summary22.py"
python "$XX/readcheck22.py"
python "$XX/verify22.py"
bash "$XX/render.sh"
python "$XX/report22.py"
node "$XX/proof.cjs"
```

全流程入口依次为 data22.py、core22.py、eval22.py p0、eval22.py main、audit22.py 和 random22.py。增补为 depth22.py 6000 3000 61036、inventory22.py labels0、inventory22.py more slots overlap、question22.py 和 match22.py。已保存结果时不用重跑这些前向。原生模型来自 V7 固定版本，读取实现见 [Replay](../../../../../../Projects/small-model-moe/code/1223_write_mechanism/probe.py#L43)。完整的计算误差、历史评分核对和中断修正见[日志](../../../explore/1223_common_update/log.md)。
